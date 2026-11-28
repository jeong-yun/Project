"""push 범위 계산·출력 해석 (prepush.py) — 범위는 임시 git 저장소로 실제 git 에 물어서 확인한다."""

import hashlib
import subprocess
from pathlib import Path

import pytest

import gitleaks_tool
import prepush
import pytest_select

ZERO = prepush.ZERO
REPO_ROOT = prepush.HERE.parents[1]


def run(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    """원격(bare) + 내 PC 저장소. main 에 커밋 하나를 올려 둔 상태."""
    remote = tmp_path / "remote.git"
    local = tmp_path / "local"
    run(tmp_path, "init", "--bare", "-b", "main", str(remote))
    run(tmp_path, "init", "-b", "main", str(local))
    for k, v in (("user.name", "t"), ("user.email", "t@example.com"), ("core.autocrlf", "false")):
        run(local, "config", k, v)
    run(local, "remote", "add", "origin", str(remote))
    commit(local, "README.md", "hi")
    run(local, "push", "-q", "origin", "main")
    return remote, local


def commit(repo: Path, path: str, text: str) -> str:
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")
    run(repo, "add", path)
    run(repo, "commit", "-q", "-m", f"change {path}")
    return run(repo, "rev-parse", "HEAD")


def new_commits(repo, revs):
    return set(run(repo, "rev-list", *revs).split())


def test_parse_push_lines():
    text = f"refs/heads/main abc refs/heads/check/main {ZERO}\n\nbad line\n"
    assert prepush.parse_push_lines(text) == [prepush.Update("refs/heads/main", "abc", "refs/heads/check/main", ZERO)]


def test_delete_push_has_no_range():
    assert prepush.rev_args(prepush.Update("(delete)", ZERO, "refs/heads/x", "abc"), "--remotes=origin", lambda s: True) is None


def test_remote_filter_named_or_url():
    assert prepush.remote_filter("origin", ["origin"]) == "--remotes=origin"
    assert prepush.remote_filter("https://github.com/a/b.git", ["origin"]) == "--remotes"


def test_existing_branch_range_is_remote_to_local(repos):
    _, local = repos
    old = run(local, "rev-parse", "HEAD")
    a = commit(local, "LLM/Agent_office/core/feeds.py", "x = 1")
    b = commit(local, "docs/한글 이름.md", "doc")
    revs = prepush.rev_args(prepush.Update("refs/heads/main", b, "refs/heads/main", old), "--remotes=origin",
                            lambda s: prepush.commit_known(local, s))
    assert new_commits(local, revs) == {a, b}
    assert prepush.changed_files(local, revs) == ["LLM/Agent_office/core/feeds.py", "docs/한글 이름.md"]


def test_new_branch_range_excludes_commits_already_on_remote(repos):
    """main:check/main 처음 push — 원격 main 에 이미 있는 커밋은 빼고 새 커밋만."""
    _, local = repos
    a = commit(local, "a.py", "a")
    revs = prepush.rev_args(prepush.Update("refs/heads/main", a, "refs/heads/check/main", ZERO), "--remotes=origin",
                            lambda s: prepush.commit_known(local, s))
    assert new_commits(local, revs) == {a}


def test_unknown_remote_sha_falls_back_to_not_on_any_remote(repos):
    """다른 PC 가 올린 원격 커밋을 아직 받지 않았을 때도 범위를 정할 수 있다."""
    _, local = repos
    a = commit(local, "a.py", "a")
    unknown = "1234567890" * 4
    assert not prepush.commit_known(local, unknown)
    revs = prepush.rev_args(prepush.Update("refs/heads/main", a, "refs/heads/check/main", unknown), "--remotes=origin",
                            lambda s: prepush.commit_known(local, s))
    assert new_commits(local, revs) == {a}


def test_check_branch_behind_main_skips_commits_already_on_main(repos):
    """main 에 직접 올린 뒤 check/main 으로 올릴 때, main 에 이미 있는 커밋은 다시 보지 않는다."""
    _, local = repos
    run(local, "push", "-q", "origin", "main:check/main")
    check_old = run(local, "rev-parse", "HEAD")
    direct = commit(local, "direct.py", "d")
    run(local, "push", "-q", "origin", "main")
    run(local, "fetch", "-q", "origin")
    mine = commit(local, "mine.py", "m")
    revs = prepush.rev_args(prepush.Update("refs/heads/main", mine, "refs/heads/check/main", check_old), "--remotes=origin",
                            lambda s: prepush.commit_known(local, s))
    assert new_commits(local, revs) == {mine}
    assert direct not in new_commits(local, revs)


def test_worktree_clean_check(repos):
    _, local = repos
    commit(local, "proj/a.py", "a")
    assert prepush.worktree_is_clean(local, ["proj"])
    (local / "proj" / "new_test.py").write_text("x", encoding="utf-8")
    assert not prepush.worktree_is_clean(local, ["proj"])
    assert prepush.worktree_is_clean(local, ["other"])


def test_test_env_blanks_keys_and_reads_env_example(tmp_path, monkeypatch):
    ao = tmp_path / "LLM" / "Agent_office"
    ao.mkdir(parents=True)
    (ao / ".env.example").write_text("# x\nNEW_SERVICE_KEY=\n# OPTIONAL_TOKEN=\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    monkeypatch.setenv("NEW_SERVICE_KEY", "secret")
    env = prepush.test_env(tmp_path)
    assert env["OPENAI_API_KEY"] == "" and env["NEW_SERVICE_KEY"] == "" and env["OPTIONAL_TOKEN"] == ""
    assert env["LANGSMITH_TRACING"] == "false"


def test_test_env_drops_git_location_vars(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_DIR", "C:/elsewhere/.git")
    monkeypatch.setenv("GIT_WORK_TREE", "C:/elsewhere")
    env = prepush.test_env(tmp_path)
    assert "GIT_DIR" not in env and "GIT_WORK_TREE" not in env


def test_output_parsing():
    out = "....\nFAILED tests/test_a.py::test_x - assert 1 == 2\nERROR tests/test_b.py - ModuleNotFoundError\n"
    assert prepush.failed_lines(out) == ["FAILED tests/test_a.py::test_x - assert 1 == 2",
                                         "ERROR tests/test_b.py - ModuleNotFoundError"]
    assert prepush.collection_error("!!! Interrupted: 1 error during collection !!!")
    assert not prepush.collection_error("1 failed, 3 passed")
    assert prepush.missing_module("E   ModuleNotFoundError: No module named 'pygame'") == "pygame"


def test_select_plugin_matching():
    want = ["tests/test_a.py", "tests/test_b.py::test_y"]
    assert pytest_select.matches("tests/test_a.py::test_x", want)
    assert pytest_select.matches("tests/test_b.py::test_y[1]", want)
    assert not pytest_select.matches("tests/test_b.py::test_yz", want)
    assert not pytest_select.matches("tests/test_ab.py::test_x", want)


def test_fmt_secs():
    assert prepush.fmt_secs(42.4) == "42초"
    assert prepush.fmt_secs(75) == "1분 15초"


def test_pytest_plan_collect_modes():
    import select_tests as st

    chosen = st.RunList(run={"tests/test_a.py": "x", "tests/test_b.py::t": "y"}, left_to_ci=["tests/test_c.py"])
    assert prepush.pytest_plan(chosen, "near", full=False) == (
        ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"], ["tests/test_a.py", "tests/test_b.py::t"])
    assert prepush.pytest_plan(chosen, "all", full=False) == ([], ["tests/test_a.py", "tests/test_b.py::t"])
    assert prepush.pytest_plan(chosen, "near", full=True) == ([], None)


# ─────────────────────────── 비밀 검사 명령 (run_gitleaks) ───────────────────────────
# git log -p 는 병합 커밋의 변경을 기본으로 보여 주지 않는다. 병합하면서 직접 넣은 줄(충돌 해결 등)도 검사되게
# 내 PC 검사(prepush.py)와 CI(secret-scan.yml)가 같은 병합 옵션을 쓴다 — 한쪽만 바꾸면 아래 테스트가 잡는다.

MERGE_OPT = "--diff-merges=first-parent"
GIT_FAILED = "[git] fatal:"   # gitleaks 가 git log 의 오류를 옮겨 적는 줄


def fake_gitleaks(monkeypatch, code=0, out=""):
    """gitleaks 를 부르지 않고, run_gitleaks 가 만든 명령만 모은다."""
    cmds = []

    def fake_run(cmd, cwd, env=None, indent=""):
        cmds.append(cmd)
        return code, out

    monkeypatch.setattr(gitleaks_tool, "installed_version", lambda exe=None: gitleaks_tool.VERSION)
    monkeypatch.setattr(prepush, "run_streamed", fake_run)
    monkeypatch.setattr(prepush, "say", lambda msg="": None)
    return cmds


def test_gitleaks_is_told_to_show_merge_commits(tmp_path, monkeypatch):
    """범위가 여러 개여도(브랜치 여러 개 push), 새 브랜치 모양이어도 범위마다 병합 옵션이 붙는다."""
    cmds = fake_gitleaks(monkeypatch)
    res = prepush.Result()
    prepush.run_gitleaks(tmp_path, [["aaa..bbb", "--not", "--remotes=origin"], ["ccc", "--not", "--remotes"]], "bbb", res)
    assert [c[c.index("--log-opts") + 1] for c in cmds] == [f"{MERGE_OPT} aaa..bbb --not --remotes=origin",
                                                          f"{MERGE_OPT} ccc --not --remotes"]
    assert not res.failures


def test_ci_secret_scan_matches_this_check():
    """CI 의 gitleaks 명령도 같은 병합 옵션을 쓰고, git log 실패를 통과로 보지 않는다."""
    text = (REPO_ROOT / ".github" / "workflows" / "secret-scan.yml").read_text(encoding="utf-8")
    scans = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("gitleaks git ")]
    assert scans, "secret-scan.yml 에서 'gitleaks git' 명령을 찾지 못함"
    for ln in scans:
        assert f'--log-opts="{MERGE_OPT} ' in ln, ln
    for mark in prepush.NOT_SCANNED:  # 내 PC 검사가 '검사하지 못함'으로 보는 표시를 CI 도 모두 본다
        assert mark in text.replace("\\[", "[").replace("\\]", "]"), mark


@pytest.mark.parametrize("lines", [
    [f"10:19PM ERR {GIT_FAILED} invalid value for '--diff-merges'", "10:19PM INF 0 commits scanned."],
    # git 이 경고만 내도(예: .gitattributes 의 '!' 줄) gitleaks 는 읽기를 멈추고 0 으로 끝난다 — git log 자체는 성공이라 'fatal' 이 없다
    ["10:19PM ERR [git] warning: Negative patterns are ignored in git attributes", '10:19PM ERR error="stderr is not empty"',
     "10:19PM INF 1 commits scanned."],
])
def test_git_error_reported_by_gitleaks_is_not_a_pass(tmp_path, monkeypatch, lines):
    """gitleaks 8.30.1 은 git log 가 실패하거나 경고를 내면 커밋을 끝까지 읽지 않고도 0('no leaks found')으로 끝난다."""
    out = "\n".join([*lines, "10:19PM INF no leaks found"])
    fake_gitleaks(monkeypatch, code=0, out=out)
    res = prepush.Result()
    prepush.run_gitleaks(tmp_path, [["aaa..bbb"]], "bbb", res)
    assert len(res.failures) == 1 and not res.secret_found


def fake_token() -> str:
    """gitleaks 기본 규칙(GitHub 토큰)에 걸리는 모양의 가짜 값. 파일에 그대로 적으면 이 저장소의 비밀 검사에 걸리므로 실행 중에 만든다."""
    return "gh" + "p_" + hashlib.sha256(b"prepush merge test").hexdigest()[:36]


@pytest.fixture(scope="module")
def merge_repo(tmp_path_factory):
    """진짜 gitleaks 로 볼 임시 저장소 (원격 없음). 돌려주는 값: (저장소, 이름 → 커밋).
    base 에서 갈라진 가지 셋 —
      ctl    : 보통 커밋이 가짜 값을 넣음 (대조군)
      merged : 곁가지를 병합하면서, 병합 커밋에만 가짜 값을 넣음
      undone : 곁가지에서 넣었다가 지운 뒤 병합 (병합 결과에는 값이 없음)"""
    if gitleaks_tool.installed_version() != gitleaks_tool.VERSION:
        pytest.skip(f"gitleaks {gitleaks_tool.VERSION} 이 없음 — tools/setup_prepush.bat 를 실행하면 이 테스트도 돈다")
    repo = tmp_path_factory.mktemp("merge")
    run(repo, "init", "-b", "main")
    for k, v in (("user.name", "t"), ("user.email", "t@example.com"), ("core.autocrlf", "false")):
        run(repo, "config", k, v)
    line = f'token = "{fake_token()}"'
    # 이 저장소의 진짜 설정으로 검사한다 (run_gitleaks 는 보내는 커밋에 든 .gitleaks.toml 을 쓴다)
    commit(repo, ".gitleaks.toml", (REPO_ROOT / ".gitleaks.toml").read_text(encoding="utf-8"))
    sha = {"base": commit(repo, "f.txt", "a")}

    def branch(name):
        run(repo, "checkout", "-q", "-b", name, sha["base"])

    branch("ctl")
    sha["ctl"] = commit(repo, "f.txt", f"a\n{line}")

    branch("side")
    commit(repo, "g.txt", "b")
    branch("merged")
    commit(repo, "h.txt", "c")
    run(repo, "merge", "--no-ff", "--no-commit", "side")
    (repo / "f.txt").write_text(f"a\n{line}", encoding="utf-8")   # 어느 부모에도 없는 줄
    run(repo, "add", "f.txt")
    run(repo, "commit", "-q", "-m", "merge side")
    sha["merged"] = run(repo, "rev-parse", "HEAD")

    branch("side2")
    commit(repo, "s.txt", line)
    commit(repo, "s.txt", "clean")
    branch("undone")
    commit(repo, "k.txt", "k")
    run(repo, "merge", "--no-ff", "-q", "-m", "merge side2", "side2")
    sha["undone"] = run(repo, "rev-parse", "HEAD")
    return repo, sha


def real_scan(monkeypatch, repo, revs, tip) -> prepush.Result:
    monkeypatch.setattr(prepush, "say", lambda msg="": None)
    res = prepush.Result()
    prepush.run_gitleaks(repo, [revs], tip, res)
    return res


def test_real_gitleaks_finds_value_added_by_ordinary_commit(merge_repo, monkeypatch):
    """대조군 — 가짜 값이 이 저장소 설정에서 실제로 걸리는 모양인지."""
    repo, sha = merge_repo
    assert real_scan(monkeypatch, repo, [f"{sha['base']}..{sha['ctl']}"], sha["ctl"]).secret_found


def test_real_gitleaks_finds_value_only_the_merge_commit_adds(merge_repo, monkeypatch):
    repo, sha = merge_repo
    assert real_scan(monkeypatch, repo, [f"{sha['base']}..{sha['merged']}"], sha["merged"]).secret_found
    # 새 브랜치 push 모양: 범위 대신 '<커밋> --not --remotes…'
    assert real_scan(monkeypatch, repo, [sha["merged"], "--not", "--remotes=origin"], sha["merged"]).secret_found


def test_real_gitleaks_still_reads_side_branch_commits(merge_repo, monkeypatch):
    """곁가지에서 넣었다가 지운 값도 올라가는 커밋에는 남는다. 병합 옵션을 '첫 부모 줄기만 따라가기'(--first-parent)로 바꾸면 놓친다."""
    repo, sha = merge_repo
    assert real_scan(monkeypatch, repo, [f"{sha['base']}..{sha['undone']}"], sha["undone"]).secret_found


def test_real_gitleaks_git_error_is_not_a_pass(merge_repo, monkeypatch):
    """없는 커밋으로 범위를 주면 git log 가 실패한다 — 진짜 gitleaks 가 그때 내는 출력으로 확인한다."""
    repo, sha = merge_repo
    res = real_scan(monkeypatch, repo, [f"{'1234567890' * 4}..{sha['merged']}"], sha["merged"])
    assert res.failures and not res.secret_found
