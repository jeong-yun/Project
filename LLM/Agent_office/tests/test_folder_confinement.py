"""폴더 가두기 — 폴더를 읽고 쓰는 코드가 고른 폴더 밖으로 나가지 않는지 (보안 점검 run-1 의 세 항목).

  읽기 : 증적 폴더(governance.read_evidence_dir)·IaC 폴더(iac.read_dir)는 숨김 폴더(.git 등)와
         링크(심볼릭 링크·윈도우 정션)를 읽지 않는다 — 고르지 않은 글이 모델 프롬프트로 나가지 않게
  쓰기 : 외부 스캐너용 임시 사본(iac.run_external)은 임시 폴더 안에만 쓴다 — 파일 이름에 절대 경로나 ".." 가 있어도

모두 임시 폴더의 가짜 파일만 쓴다. 외부 스캐너는 실행하지 않는다 (subprocess.run 을 바꿔치기).
"""

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from core import governance, iac
from core.tools import governance_evidence, iac_scan

OUTSIDE = "DUMMY-OUTSIDE"  # 폴더 밖 파일의 글 — 결과 어디에도 나오면 안 된다


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def link():
    """link(자리, 가리킬 곳) — 심볼릭 링크를 만든다. 윈도우는 권한이 없으면 만들 수 없어, 폴더는 정션(권한 없이 된다)으로 만들고
    파일은 그 테스트를 건너뛴다 (리눅스 CI 에서 돈다). 만든 링크는 끝나면 바로 지운다 — 임시 폴더에 고리가 남지 않게."""
    made: list[Path] = []

    def make(path: Path, target: Path) -> None:
        folder = target.is_dir()
        try:
            os.symlink(target, path, target_is_directory=folder)
        except (OSError, NotImplementedError) as e:
            junction = ["cmd", "/c", "mklink", "/J", str(path), str(target)]
            if not (folder and os.name == "nt" and subprocess.run(junction, capture_output=True).returncode == 0):
                pytest.skip(f"이 PC 에서는 링크를 만들 수 없음 ({type(e).__name__})")
        made.append(path)

    yield make
    for path in made:
        try:
            os.unlink(path)  # 링크만 지운다 (가리키는 곳은 그대로)
        except OSError:
            pass


@pytest.fixture
def outside(tmp_path) -> Path:
    """고른 폴더 "밖"의 파일들 (같은 임시 폴더의 옆 폴더)."""
    return write(tmp_path / "outside", {"secret.txt": OUTSIDE, "deep/secret.yaml": f"note: {OUTSIDE}\n", "Dockerfile": f"# {OUTSIDE}\n"})


# ─── 읽기: 숨김 폴더 ───────────────────────────────────────────────────────


def test_evidence_reader_skips_hidden_folders(tmp_path, models):
    """증적 폴더가 git 작업 폴더여도 .git/config 같은 숨김 폴더 안 파일은 읽지 않는다 (확장자 없는 파일도 증적이라 걸리던 것)."""
    root = write(tmp_path / "evidence", {
        ".git/config": "url = https://example.invalid/dummy.git\n", ".git/HEAD": "ref: refs/heads/main\n",
        ".hidden/notes.txt": "x", "sub/.secret/x.md": "x", ".hidden.txt": "x",
        "sub/ok.txt": "ok", "sshd_config": "PermitRootLogin no\n"})
    assert governance.read_evidence_dir(root) == {"sshd_config": "PermitRootLogin no\n", "sub/ok.txt": "ok"}

    res = governance_evidence.run("", {"framework": "ISMS-P", "evidence_dir": str(root)}, models)
    assert "example.invalid" not in res.content and "example.invalid" not in res.harness_options["evidence_text"]
    assert "증적 파일 2개" in res.content
    # drift: 현재 폴더에만 있는 .git 파일이 "새로 생김"으로 통째로 들어가지 않는다
    before = write(tmp_path / "before", {"sub/ok.txt": "ok", "sshd_config": "PermitRootLogin no\n"})
    assert governance.config_drift(governance.read_evidence_dir(before), governance.read_evidence_dir(root)) == ""


def test_iac_reader_skips_hidden_folders(tmp_path):
    root = write(tmp_path / "iac", {".terraform/modules/vpc/main.tf": "x", ".git/hooks.yaml": "a: 1", "k8s/.cache/web.yaml": "a: 1",
                                    ".hidden.tf": "x", "k8s/web.yaml": "a: 1\n", "main.tf": ""})
    assert iac.read_dir(root) == {"k8s/web.yaml": "a: 1\n", "main.tf": ""}


# ─── 읽기: 링크 ────────────────────────────────────────────────────────────


def test_readers_skip_file_links(tmp_path, outside, link, models):
    """폴더 안의 파일 링크는 읽지 않는다 — 링크 이름(leak.yaml)만 보고 폴더 밖 파일의 글을 읽던 것."""
    root = write(tmp_path / "scan", {"ok.yaml": "a: 1\n", ".hidden/inside.yaml": "b: 2\n"})
    link(root / "leak.yaml", outside / "secret.txt")
    link(root / "leak.conf", outside / "secret.txt")
    link(root / "Dockerfile", outside / "Dockerfile")
    link(root / "alias.yaml", root / ".hidden" / "inside.yaml")  # 폴더 안의 숨김 파일을 다른 이름으로 가리키는 링크
    link(root / "gone.yaml", tmp_path / "no_such_file")  # 끊어진 링크
    link(root / "loop.yaml", root / "loop.yaml")  # 자기 자신을 가리키는 링크 (3.11 은 풀다가 RuntimeError)

    assert iac.read_dir(root) == {"ok.yaml": "a: 1\n"}
    assert governance.read_evidence_dir(root) == {"ok.yaml": "a: 1\n"}
    scan = iac_scan.run("q", {"iac_dir": str(root), "external": False}, models)
    evidence = governance_evidence.run("q", {"framework": "ISMS-P", "evidence_dir": str(root)}, models)
    assert OUTSIDE not in scan.content and OUTSIDE not in evidence.content
    assert list(scan.harness_options["iac_files"]) == ["ok.yaml"] and OUTSIDE not in evidence.harness_options["evidence_text"]


def test_readers_skip_linked_folders(tmp_path, outside, link):
    """폴더 링크(윈도우 정션 포함) 안으로 들어가지 않는다 — 밖의 폴더도, 안의 숨김 폴더를 다른 이름으로 가리키는 것도."""
    root = write(tmp_path / "scan", {"ok.yaml": "a: 1\n", "sub/ok.txt": "ok", ".git/config.yaml": "c: 3\n"})
    link(root / "linked", outside)
    link(root / "sub" / "alias", root / ".git")
    link(root / "sub" / "again", root)  # 자기 위 폴더를 가리키는 고리

    assert iac.read_dir(root) == {"ok.yaml": "a: 1\n"}
    assert governance.read_evidence_dir(root) == {"ok.yaml": "a: 1\n", "sub/ok.txt": "ok"}


def test_linked_root_folder_is_still_read(tmp_path, link):
    """고른 폴더 자체가 링크인 것은 괜찮다 (사용자가 직접 고른 곳) — 그 안의 진짜 파일은 읽는다."""
    real = write(tmp_path / "real", {"k8s/web.yaml": "a: 1\n", "notes.txt": "ok"})
    link(tmp_path / "shortcut", real)
    assert iac.read_dir(tmp_path / "shortcut") == {"k8s/web.yaml": "a: 1\n"}
    assert governance.read_evidence_dir(tmp_path / "shortcut") == {"k8s/web.yaml": "a: 1\n", "notes.txt": "ok"}


# ─── 쓰기: 외부 스캐너 임시 폴더 ─────────────────────────────────────────────


@pytest.fixture
def scan_temp(tmp_path, monkeypatch) -> Path:
    """외부 스캐너 임시 폴더가 tmp_path 아래에 생기게 — 막지 못했을 때 새는 곳도 tmp_path 안이라 해가 없다."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    return temp


@pytest.fixture
def fake_scanner(monkeypatch) -> list[dict]:
    """subprocess.run 대역 — 스캐너를 실행하지 않고, 불린 순간 검사 폴더에 있던 파일과 명령을 적어 둔다."""
    calls: list[dict] = []

    def fake_run(args, **kw):
        root = Path(kw["cwd"])
        calls.append({"args": args, "root": root, "files": sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())})
        return subprocess.CompletedProcess(args, 0, stdout="[]", stderr="")

    monkeypatch.setattr(iac.subprocess, "run", fake_run)
    return calls


def tree(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def test_run_external_writes_only_inside_its_temp_folder(tmp_path, scan_temp, fake_scanner):
    """파일 이름이 임시 폴더 밖을 가리키면(절대 경로, "..", 윈도우식 표기) 쓰지 않고 메모만 남긴다. 보통 이름은 그대로 검사한다."""
    bad = ["../escape.tf", "modules/../../escape.yaml", "..\\escape_win.tf", "../Dockerfile",
           str(tmp_path / "abs" / "probe.yaml"), str(tmp_path / "abs" / "Dockerfile")]
    if os.name != "nt":  # 윈도우에서는 위의 절대 경로가 곧 드라이브 표기다 (없는 드라이브에 쓰려다 나는 오류를 피한다)
        bad += ["C:\\drive\\probe.tf", "C:probe.tf", "\\\\server\\share\\probe.yaml"]
    good = {"modules/a/main.tf": "", "Dockerfile": "FROM a:1\n"}
    before = tree(tmp_path)

    found, notes = iac.run_external({**dict.fromkeys(bad, "a: 1\n"), **good}, ["checkov", "hadolint"])

    assert tree(tmp_path) == before  # 임시 폴더는 지워졌고, 그 밖에는 아무것도 생기지 않았다
    assert [c["files"] for c in fake_scanner] == [["Dockerfile", "modules/a/main.tf"]] * 2  # checkov 1번 + hadolint 는 안전한 Dockerfile 1번
    hadolint = fake_scanner[1]
    assert hadolint["args"][0] == "hadolint" and Path(hadolint["args"][-1]) == hadolint["root"] / "Dockerfile"
    assert found == [] and len(notes) == len(bad) and all(any(n.startswith(f"{name}:") for n in notes) for name in bad)


@pytest.mark.parametrize("typed, kept", [
    ("../escape.tf", "escape.tf"), ("modules/../../escape.yaml", "escape.yaml"), ("..\\escape_win.tf", "escape_win.tf"),
    ("/abs/dir/deploy.yaml", "deploy.yaml"), ("C:\\infra\\main.tf", "main.tf"), ("C:/infra/main.tf", "main.tf"), ("C:main.tf", "main.tf"),
    ("\\\\server\\share\\Dockerfile", "Dockerfile"),
])
def test_scan_tool_keeps_only_the_name_of_a_path_like_file_name(typed, kept):
    """업무 양식의 "파일 이름"에 경로를 적어도 이름만 쓴다 (collect 는 디스크에 쓰지 않으므로 어떤 이름을 넣어도 해가 없다)."""
    files, _, notes = iac_scan.collect({"iac": "a: 1\n", "iac_name": typed})
    assert list(files) == [kept] and any("이름만" in n and kept in n for n in notes)


def test_scan_tool_with_a_scanner_writes_nothing_outside(tmp_path, scan_temp, fake_scanner, monkeypatch, models):
    """외부 스캐너가 있을 때 붙여 넣은 글이 파일 이름에 적힌 경로(임시 폴더 밖)에 쓰이지 않는다."""
    monkeypatch.setattr(iac, "available_scanners", lambda: ["checkov"])
    before = tree(tmp_path)
    res = iac_scan.run("", {"iac": "a: 1\n", "iac_name": "../escape.yaml"}, models)
    assert list(res.harness_options["iac_files"]) == ["escape.yaml"] and any("이름만" in n for n in res.notes)
    assert tree(tmp_path) == before and [c["files"] for c in fake_scanner] == [["escape.yaml"]]


def test_scan_tool_keeps_nested_relative_file_names(scan_temp, fake_scanner, monkeypatch, models):
    monkeypatch.setattr(iac, "available_scanners", lambda: ["checkov"])
    res = iac_scan.run("", {"iac": "a: 1\n", "iac_name": "modules/a/deploy.yaml"}, models)
    assert list(res.harness_options["iac_files"]) == ["modules/a/deploy.yaml"] and not any("이름만" in n for n in res.notes)
    assert [c["files"] for c in fake_scanner] == [["modules/a/deploy.yaml"]]
