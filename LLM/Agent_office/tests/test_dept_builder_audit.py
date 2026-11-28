"""🆕 새 부서 초안(core/dept_builder) — 모델이 낸 '필요한 도구' 글이 주석 줄을 벗어나 team.yaml 의 설정이 되지 않는다.

draft() 는 필요한 도구를 '#' 주석으로만 적는다. 글 안의 줄바꿈을 그대로 두면 그 뒤가 주석이 아니라 살아 있는 설정 줄이 된다
(예: skills_from 으로 teams/ 밖 폴더의 *.md 를 프롬프트에 넣기, legacy.team 으로 다음 실행의 설정 검사를 실패시키기).
validate() 는 사람이 미리 보기에서 직접 그런 줄을 적어도 받지 않는다.
"""

import pytest
import yaml

from core import dept_builder
from core.config import load_models, load_ranks
from core.dept_builder import DeptBuildError

QUESTION = "부가세 신고서 초안을 만들어 줘"
TOOL = "웹 검색 (필요하면 사람이 켬)"
# (끼워 넣는 글, 주석 줄에 남아야 하는 모양) — YAML 이 줄바꿈으로 보는 글자 전부: LF · CRLF · CR · NEL · LS · PS
BREAKOUTS = {
    "lf": ("x\nlegacy:\n  team: general", "#   - x legacy: team: general"),
    "crlf": ("x\r\nskills_from: [..]", "#   - x skills_from: [..]"),
    "cr": ("x\rtools: [web_search]", "#   - x tools: [web_search]"),
    "nel": ("x\x85features: [a]", "#   - x features: [a]"),
    "ls": ("x\u2028private: true", "#   - x private: true"),
    "ps": ("x\u2029verification: {}", "#   - x verification: {}"),
}


def proposal(**extra) -> dict:
    base = {
        "dept_id": "tax_dept", "dept_name": "세무부", "emoji": "🧾", "dept_description": "세금 신고서 초안을 만든다",
        "head_persona": "세법 조항과 숫자 계산을 먼저 본다.", "team_id": "vat_team", "team_name": "🧾 부가세팀",
        "team_description": "부가세 신고서 초안", "scope_summary": "부가세 신고", "accepts": ["부가세 신고서 초안"],
        "rejects": [], "keywords": ["부가세"], "review_criteria": ["세액 계산이 맞는가"],
        "members": [{"id": "lead", "rank": "team_lead", "name": "팀장", "specialty": "세무 총괄"},
                    {"id": "law", "rank": "staff", "name": "사원·세법", "specialty": "세법 조사"}],
        "tools_needed": [TOOL],
    }
    return {**base, **extra}


def draft(question: str = QUESTION, **extra) -> tuple[str, str]:
    return dept_builder.draft(proposal(**extra), question, [r.id for r in load_ranks()])


def check(dept_text: str, team_text: str, tmp_path, team_ids: frozenset = frozenset()):
    return dept_builder.validate(dept_text, team_text, team_ids=set(team_ids), dept_ids=set(), ranks=load_ranks(),
                                 models=load_models(), teams_dir=tmp_path)


def live_lines(text: str) -> list[str]:
    """주석이 아닌 줄 — 설정으로 읽히는 줄. (splitlines 는 YAML 이 줄바꿈으로 보는 글자를 모두 줄바꿈으로 본다.)"""
    return [line for line in text.splitlines() if not line.startswith("#")]


@pytest.mark.parametrize("key", BREAKOUTS)
def test_line_break_in_tools_needed_stays_inside_the_comment(key, tmp_path):
    item, comment = BREAKOUTS[key]
    plain_text = draft()[1]
    dept_text, team_text = draft(tools_needed=[item, TOOL])
    assert live_lines(team_text) == live_lines(plain_text)  # 설정 줄은 평범한 초안과 같다 — 끼어든 줄 없음
    assert yaml.safe_load(team_text) == yaml.safe_load(plain_text)
    assert comment in team_text.splitlines() and f"#   - {TOOL}" in team_text.splitlines()  # 글은 주석 한 줄로 남는다
    team = check(dept_text, team_text, tmp_path)[1]
    assert not {"legacy", "skills_from", "features", "private", "verification"} & team.keys() and team["tools"] == []


def test_any_character_in_tools_needed_or_question_keeps_the_draft_readable():
    """제어 문자·줄 나눔 글자가 무엇이든 초안은 YAML 로 읽히고 설정 줄이 늘지 않는다 (BMP 전체 + 그 밖 몇 글자)."""
    every = "".join(map(chr, range(0x10000))) + "\U0001F9FE\U000E0001\U0010FFFF"
    plain_text = draft()[1]
    team_text = draft(tools_needed=[every])[1]
    assert live_lines(team_text) == live_lines(plain_text)
    assert yaml.safe_load(team_text) == yaml.safe_load(plain_text)
    question = "첫 줄\x00\x07\nlegacy: {team: general}\u2028skills_from: [..]"
    team = yaml.safe_load(draft(question)[1])
    assert team.keys() == yaml.safe_load(plain_text).keys()
    assert team["free_examples"][0]["question"] == question  # 처음 맡긴 질문 값은 그대로 (따옴표 안에 안전하게 적힌다)


def test_empty_tools_needed_is_still_noted():
    assert "#   - (없음)" in draft(tools_needed=[])[1].splitlines()


@pytest.mark.parametrize("entry", ["..", "../core", "_shared/../../core"])
def test_validate_rejects_skills_from_outside_teams(entry, tmp_path):
    dept_text, team_text = draft()
    with pytest.raises(DeptBuildError, match="skills_from"):
        check(dept_text, f"{team_text}skills_from: ['{entry}']\n", tmp_path)


def test_validate_still_accepts_shared_skills_folder(tmp_path):
    dept_text, team_text = draft()
    assert check(dept_text, team_text + "skills_from: [_shared/style]\n", tmp_path)[1]["skills_from"] == ["_shared/style"]


def test_validate_rejects_legacy_that_names_an_existing_team(tmp_path):
    """legacy.team 이 지금 있는 팀이면 저장한 뒤 앱이 설정 오류로 멈춘다 (모든 팀을 함께 보는 검사에서만 걸렸다)."""
    dept_text, team_text = draft()
    with pytest.raises(DeptBuildError, match="legacy"):
        check(dept_text, team_text + "legacy: {team: general}\n", tmp_path, team_ids=frozenset({"general"}))
    team = check(dept_text, team_text + "legacy: {team: old_gone}\n", tmp_path, team_ids=frozenset({"general"}))[1]
    assert team["legacy"] == {"team": "old_gone"}  # 지금은 없는 옛 팀 id 는 그대로 된다


def test_validate_rejects_team_id_that_another_team_keeps_as_its_old_id(tmp_path):
    """새 팀 id 가 다른 팀이 이어 받는 옛 팀 id(legacy.team)와 같으면, 저장한 뒤 모든 팀을 함께 보는 검사가 실패해 앱이 멈춘다."""
    dept_text, team_text = draft()
    kwargs = dict(team_ids=set(), dept_ids=set(), ranks=load_ranks(), models=load_models(), teams_dir=tmp_path)
    with pytest.raises(DeptBuildError, match="옛 팀"):
        dept_builder.validate(dept_text, team_text, legacy_ids={"vat_team"}, **kwargs)
    assert dept_builder.validate(dept_text, team_text, legacy_ids={"other_old"}, **kwargs)[1]["name"] == "🧾 부가세팀"
