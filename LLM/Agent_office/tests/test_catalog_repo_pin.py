"""카탈로그 저장소 찾기 — 카탈로그 폴더 안에 git 폴더 모양 파일(HEAD·objects·refs·config)이 있어도
앱의 git 명령(core/catalog.repo_root · git)이 그 폴더를 저장소로 쓰지 않는다. 임시 폴더의 저장소만 쓴다.

카탈로그 폴더의 내용은 원격(GitHub)에서 받아 온다. git 은 시작 폴더가 git 폴더 모양이면 그 폴더를 저장소로 보고
그 안의 config 를 쓴다 — 그러면 앱의 fetch·push 주소 같은 설정을 받아 온 파일이 정하게 된다.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from core import catalog as cat

MARKER = "audit.marker"  # 어느 저장소의 config 를 읽었는지 가리는 표시 키 (값: outer · embedded)
ENTRY = "[Perf]보기 항목(Sample Entry, SE) (작성일: 26.01.01)\n1. 정의 및 개념\n - 테스트용 항목.\n"
WORKTREE_CONFIG = "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tworktree = .\n"


def _git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _same(found, expected) -> bool:
    return found is not None and Path(found).resolve() == Path(expected).resolve()


def _new_repo(work: Path) -> Path:
    """바깥 저장소 — 카탈로그는 Term/Every_day, config 에 표시 키 outer. 카탈로그 폴더를 돌려준다."""
    root = work / "Term" / "Every_day"
    root.mkdir(parents=True)
    (root / cat.CATEGORY_FILES["AI-Model"]).write_text(ENTRY, encoding="utf-8")
    _git("init", "-b", "main", ".", cwd=work)
    _git("config", "user.email", "t@example.com", cwd=work)
    _git("config", "user.name", "t", cwd=work)
    _git("config", MARKER, "outer", cwd=work)
    _git("add", ".", cwd=work)
    _git("commit", "-m", "base", cwd=work)
    return root


def _plant(folder: Path, tmp_path: Path, worktree: bool) -> None:
    """folder 에 bare 저장소 모양 파일을 둔다 (git init --bare 로 만든 것을 복사). config 에는 표시 키 embedded 만 더한다.
    worktree=True 면 'bare 가 아니고 작업 폴더는 여기'라고 적는다 — git 이 이 폴더를 최상위 폴더로 출력하는 모양."""
    bare = tmp_path / "planted.git"
    _git("init", "--bare", "-b", "main", str(bare), cwd=tmp_path)
    for name in ("HEAD", "objects", "refs", "config"):
        src = bare / name
        (shutil.copytree if src.is_dir() else shutil.copy)(src, folder / name)
    config = folder / "config"
    base = WORKTREE_CONFIG if worktree else config.read_text(encoding="utf-8")
    config.write_text(base + "[audit]\n\tmarker = embedded\n", encoding="utf-8")


@pytest.fixture
def root(tmp_path):
    return _new_repo(tmp_path / "work")


both_shapes = pytest.mark.parametrize("worktree", [False, True], ids=["bare", "worktree"])


def test_catalog_in_subfolder_resolves_to_outer_repo(root, tmp_path):
    repo = cat.repo_root(root)
    assert _same(repo, tmp_path / "work")
    assert cat.git(repo, "config", "--get", MARKER) == (True, "outer")
    assert cat.git_status(repo, "Term/Every_day") == ""


def test_catalog_at_repo_top_is_still_its_own_repo(root, tmp_path):
    assert _same(cat.repo_root(tmp_path / "work"), tmp_path / "work")  # 카탈로그 폴더가 저장소 최상위인 구성


def test_korean_folder_name_resolves(tmp_path):
    root = _new_repo(tmp_path / "작업 폴더")
    assert _same(cat.repo_root(root), tmp_path / "작업 폴더")


@both_shapes
def test_bare_shaped_catalog_never_becomes_the_repo(root, tmp_path, worktree):
    _plant(root, tmp_path, worktree)
    repo = cat.repo_root(root)
    assert repo is None or _same(repo, tmp_path / "work")  # 바깥 저장소이거나 '저장소 아님' — 카탈로그 폴더는 아니다
    # 카탈로그 폴더에서 바로 git 을 불러도 그 안의 config 는 쓰이지 않는다
    assert cat.git(root, "config", "--get", MARKER)[1] != "embedded"
    ok, top = cat.git(root, "rev-parse", "--show-toplevel")
    assert not ok or _same(top, tmp_path / "work")
    assert cat.git(tmp_path / "work", "config", "--get", MARKER) == (True, "outer")  # 바깥 저장소는 그대로 쓸 수 있다


@both_shapes
def test_bare_shaped_folder_outside_any_repo_is_no_repo(tmp_path, monkeypatch, worktree):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))  # 임시 폴더 위쪽 저장소는 찾지 않게
    folder = tmp_path / "plain"
    folder.mkdir()
    _plant(folder, tmp_path, worktree)
    assert cat.repo_root(folder) is None
    assert cat.git(folder, "config", "--get", MARKER)[1] != "embedded"


def test_repo_root_accepts_only_an_upper_folder_that_holds_dot_git(root, tmp_path, monkeypatch):
    """git 이 무엇을 출력하든 (옛 git 은 safe.bareRepository 를 모른다) .git 이 있는 자기·위 폴더만 받는다.
    .git 은 git 이 추적하지 않아 받아 온 파일로는 생기지 않는다."""
    work, other = tmp_path / "work", tmp_path / "other"
    (other / ".git").mkdir(parents=True)

    def git_prints(top: str) -> None:
        done = subprocess.CompletedProcess([], 0, stdout=top + "\n", stderr="")
        monkeypatch.setattr(cat.subprocess, "run", lambda *args, **kwargs: done)

    git_prints(root.as_posix())  # 카탈로그 폴더 자신 — .git 이 없다
    assert cat.repo_root(root) is None
    git_prints(other.as_posix())  # .git 은 있지만 카탈로그의 위 폴더가 아니다
    assert cat.repo_root(root) is None
    git_prints("")
    assert cat.repo_root(root) is None
    git_prints(work.as_posix())
    assert _same(cat.repo_root(root), work)


def test_planted_files_arriving_by_sync_do_not_replace_the_repo(tmp_path):
    """받아 온 커밋이 카탈로그 폴더에 git 폴더 모양 파일을 더해도, 그 뒤의 저장소 찾기·git 명령은 바깥 저장소 것만 쓴다."""
    origin, work, web = tmp_path / "origin.git", tmp_path / "work", tmp_path / "web"
    _git("init", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    for path in (work, web):
        _git("clone", str(origin), str(path), cwd=tmp_path)
        _git("config", "user.email", "t@example.com", cwd=path)
        _git("config", "user.name", "t", cwd=path)
    root = work / "Term" / "Every_day"
    root.mkdir(parents=True)
    (root / cat.CATEGORY_FILES["AI-Model"]).write_text(ENTRY, encoding="utf-8")
    _git("add", ".", cwd=work)
    _git("commit", "-m", "base", cwd=work)
    _git("push", "-u", "origin", "main", cwd=work)
    _git("config", MARKER, "outer", cwd=work)
    _git("pull", "origin", "main", cwd=web)
    planted = web / "Term" / "Every_day"
    (planted / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (planted / "config").write_text(WORKTREE_CONFIG + "[audit]\n\tmarker = embedded\n", encoding="utf-8")
    for name in ("objects", "refs"):
        (planted / name).mkdir()
        (planted / name / ".keep").write_text("", encoding="utf-8")
    _git("add", ".", cwd=web)
    _git("commit", "-m", "planted", cwd=web)
    _git("push", "origin", "main", cwd=web)

    sync = cat.git_sync(work, root)
    assert sync.ok and sync.integrated == 1, sync
    assert all((root / name).exists() for name in ("HEAD", "config", "objects", "refs"))  # 파일은 그대로 받아 온다
    repo = cat.repo_root(root)
    assert repo is None or _same(repo, work)
    assert cat.git(root, "config", "--get", MARKER)[1] != "embedded"
    assert cat.repo_info(work, "Term/Every_day").branch == "main" and cat.ahead_behind(work) == (0, 0)


def test_sidebar_shows_bare_shaped_catalog_as_no_repository(root, tmp_path):
    """화면도 '저장소 아님'으로 그린다 — 커밋·푸시·받기 단추가 없고, 그 폴더에서 fetch 하지 않는다."""
    from streamlit.testing.v1 import AppTest

    _plant(root, tmp_path, worktree=True)

    # page 안에는 한글을 쓰지 않는다 — AppTest 가 함수 원본을 다시 읽을 때 Windows 에서 깨진다
    def page(root):
        import concept_ui

        concept_ui.refresh_git()
        concept_ui.sidebar({"concept": {"catalog_dir": root}})

    at = AppTest.from_function(page, kwargs={"root": str(root)}, default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("git 저장소가 아닙니다" in w.value for w in at.warning)
    assert not [b.key for b in at.button if b.key in ("concept_pull", "commit_sidebar", "push_sidebar")]
