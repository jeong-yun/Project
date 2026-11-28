"""scripts/prompt_ab.py measure — 모델이 쓴 파이썬 코드를 돌리는 '코드 실행 검사'의 안전 장치.

- 기본은 실행하지 않는다 (`--run-code` 를 줘야 실행). 건너뛴 검사는 통과·실패로 세지 않고 '건너뜀'으로 적는다.
- 실행할 때도 자식 프로세스에는 환경 변수를 허용 목록만 넘기고(제공처 키가 보이지 않게) 임시 폴더에서 돌린다.

모델은 부르지 않는다 — measure 는 저장된 답변 파일만 읽는다. 여기 '답변'은 테스트가 직접 쓴 무해한 코드이고,
실행됐는지는 그 코드가 임시 폴더에 만드는 표시 파일로 본다.
"""

import importlib.util
import json
import re
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prompt_ab.py"


def _load():
    spec = importlib.util.spec_from_file_location("prompt_ab", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prompt_ab = _load()

# 검사 7개를 모두 통과하는 top_ips (질문 general_code 의 완료 기준대로)
TOP_IPS = '''
import csv
from collections import Counter


def top_ips(path, n=10):
    with open(path, encoding="utf-8", newline="") as f:
        rows = [row for row in csv.reader(f) if row]
    col = 0
    if rows and "ip" in [c.strip().lower() for c in rows[0]]:
        col = [c.strip().lower() for c in rows[0]].index("ip")
        rows = rows[1:]
    counts = Counter(row[col].strip() for row in rows if len(row) > col and row[col].strip())
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
'''
PLAIN_NAME = "AB_PROBE_PLAIN"  # 키처럼 보이지 않는 이름 — 이것도 넘어가지 않아야 '허용 목록' 방식이다


def key_name() -> str:
    """가짜 키 변수 이름 — 조각을 실행할 때 이어 붙인다 (파일에 키처럼 보이는 글자가 남지 않게)."""
    return "_".join(["AB", "PROBE", "API", "KEY"])


def probe_answer(marker: Path) -> str:
    """답변 흉내: 맨 위 대입문 하나가 표시 파일을 만든다 — 실행됐다는 증거 + 그때 보인 환경 변수·작업 폴더·임시 폴더."""
    probe = (
        "import json, os, tempfile\n"
        f'MARK = open({str(marker)!r}, "w", encoding="utf-8").write(json.dumps({{'
        f'"key": os.environ.get({key_name()!r}, "없음"), "plain": os.environ.get({PLAIN_NAME!r}, "없음"), '
        '"names": sorted(os.environ), "cwd": os.getcwd(), "temp": tempfile.gettempdir()}))\n'
    )
    return f"코드입니다.\n\n```python\n{probe}{TOP_IPS}```\n\n사용 예와 주의사항은 생략.\n"


@pytest.fixture
def fake_env(monkeypatch) -> str:
    """부모(이 테스트) 환경에 가짜 값 두 개를 넣는다. 값은 실행할 때 만든 무해한 글이다."""
    value = "dummy-" + uuid.uuid4().hex
    monkeypatch.setenv(key_name(), value)
    monkeypatch.setenv(PLAIN_NAME, value)
    return value


def save_answer(root: Path, text: str, variant: str = "C") -> None:
    """lead 단계가 남기는 파일 흉내 (results/prompt_ab/general_code/)."""
    folder = root / "results" / "prompt_ab" / "general_code"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{variant}.md").write_text(text, encoding="utf-8")
    meta = {"harness": [{"validator": "python_syntax", "passed": True, "log": ""}]}
    (folder / f"{variant}.json").write_text(json.dumps(meta), encoding="utf-8")
    (folder / "phase_a.json").write_text(json.dumps({"children": [], "options": {}}), encoding="utf-8")


def measure(monkeypatch, capsys, root: Path, *flags: str) -> tuple[str, dict]:
    """`python scripts/prompt_ab.py measure --only general_code <flags>` 를 임시 결과 폴더로 돌린다. (출력, C 방식의 측정 행)"""
    monkeypatch.setattr(prompt_ab, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["prompt_ab.py", "measure", "--only", "general_code", *flags])
    prompt_ab.main()
    saved = json.loads((root / "results" / "prompt_ab" / "measure.json").read_text(encoding="utf-8"))
    return capsys.readouterr().out, saved["general_code"][0]


def test_measure_does_not_run_model_code_unless_asked(tmp_path, monkeypatch, capsys):
    marker = tmp_path / "ran.json"
    save_answer(tmp_path, probe_answer(marker))

    printed, row = measure(monkeypatch, capsys, tmp_path)

    assert not marker.exists()  # 답변의 코드는 실행되지 않았다
    # 건너뛴 검사는 통과·실패 어느 쪽으로도 세지 않는다 — 숫자 칸이 아예 없고 '건너뜀'이라고 적힌다
    assert not {"code_pass", "code_total", "code_fail"} & set(row)
    assert "건너뜀" in row["code_tests"]
    assert "건너뛰었습니다" in printed and "--run-code" in printed  # 무엇을 안 했고 어떻게 켜는지
    assert (row["check_hit"], row["check_total"], row["harness_ok"]) == (4, 4, True)  # 실행 없는 측정은 그대로


def test_run_code_flag_runs_the_code_and_counts_results(tmp_path, monkeypatch, capsys, fake_env):
    marker = tmp_path / "ran.json"
    save_answer(tmp_path, probe_answer(marker))

    printed, row = measure(monkeypatch, capsys, tmp_path, "--run-code")

    assert marker.exists()  # 켜면 실행된다 — 최소 환경에서도 파이썬이 뜨고 검사 7개가 돈다
    assert (row["code_pass"], row["code_total"], row["code_fail"]) == (7, 7, {})
    assert "code_tests" not in row and "건너뛰었습니다" not in printed
    assert "실행합니다" in printed  # 켰다는 사실을 화면에 알린다
    assert json.loads(marker.read_text(encoding="utf-8"))["key"] == "없음"


def test_code_child_gets_allowlisted_env_and_temp_folder(tmp_path, fake_env):
    marker = tmp_path / "ran.json"

    result = prompt_ab.code_tests(probe_answer(marker))

    seen = json.loads(marker.read_text(encoding="utf-8"))
    assert seen["key"] == "없음" and seen["plain"] == "없음"  # 부모 환경의 값이 자식에게 보이지 않는다
    assert fake_env not in json.dumps(seen)
    assert not [name for name in seen["names"] if re.search(r"KEY|TOKEN|SECRET|PASSWORD", name.upper())]

    cwd = Path(seen["cwd"])  # 작업 폴더 = 새 임시 폴더 (끝나면 지워진다), 자식의 임시 파일도 그 안에
    assert cwd.resolve().parent == Path(tempfile.gettempdir()).resolve() and not cwd.exists()
    assert Path(seen["temp"]).resolve() == cwd.resolve()
    assert cwd.resolve() not in (Path.cwd().resolve(), prompt_ab.ROOT.resolve())
    assert all(value is True for value in result.values()) and len(result) == 7


def test_child_env_allowlist_has_no_secret_looking_names():
    assert not [name for name in prompt_ab.CHILD_ENV_KEEP if re.search(r"KEY|TOKEN|SECRET|PASSWORD|AUTH|CRED", name)]


def test_help_explains_run_code_and_its_risk(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prompt_ab.py", "--help"])
    with pytest.raises(SystemExit):
        prompt_ab.main()
    text = " ".join(capsys.readouterr().out.split())
    assert "--run-code" in text and "모델이 쓴" in text and "실행" in text and "격리" in text
