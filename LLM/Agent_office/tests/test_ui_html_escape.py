"""HTML 을 그대로 그리는 칸(st.markdown unsafe_allow_html=True)에 팀 이름·업무 제목·모델 이름이 '글자'로만 들어가는지.

이 글들은 앱이 만든 것이 아니다 — 팀 이름·업무 제목은 team.yaml(모델이 제안한 새 부서 초안일 수 있다),
모델 표시 이름은 각 사 모델 목록에서 온다. 태그가 살아서 들어가면 사용자의 앱 화면에서 그대로 그려진다.
🛎 인포메이션 센터의 같은 칸은 tests/test_reception.py 가 본다.
"""

import pytest
from streamlit.testing.v1 import AppTest

from core.config import BASE_DIR

APP = str(BASE_DIR / "app.py")


def _floor_guide_page():
    """🗂 층별 부서 안내만 그리는 작은 화면 — 팀 이름·업무 제목에 태그를 넣은 가짜 팀 하나 (building.snapshot 은 진짜)."""
    import building_ui
    from core import building
    from core.config import load_ranks, team_org
    from core.schemas import OrgNode, TaskTemplate, Team

    ranks = load_ranks()
    team = Team(id="t1", name="<b>x</b>팀", description="설명", org=OrgNode(id="lead", rank="team_lead", name="팀장"),
                tasks=[TaskTemplate(id="a", title="<img src=x> R&D 조사", question="q", goal="g")])
    cfg = {"rooms_per_floor": 4,
           "departments": [{"id": "d1", "name": "시험부", "emoji": "🧪", "color": "#112233", "teams": ["t1"]}]}
    snap = building.snapshot([team], {"t1": team_org(team, ranks)}, ranks, cfg, open_runs=[], recent={}, costs=None)
    building_ui._floor_guide(snap, lambda *a: None, lambda *a: None)


def test_floor_guide_shows_team_name_and_tasks_as_text():
    at = AppTest.from_function(_floor_guide_page, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    line = next(m for m in at.markdown if "R&" in m.value)
    assert line.allow_html and "<small>" in line.value  # 앱이 넣은 태그는 그대로
    assert "<b>x</b>" not in line.value and "<img src=x>" not in line.value
    assert "&lt;b&gt;x&lt;/b&gt;팀" in line.value and "&lt;img src=x&gt; R&amp;D 조사" in line.value  # 화면에는 원래 글자로 보인다


@pytest.fixture
def home_env(tmp_path, monkeypatch, set_keys):
    import streamlit as st

    set_keys()
    monkeypatch.setenv("AGENT_OFFICE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AGENT_OFFICE_RESULTS_DIR", str(tmp_path / "results"))
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def test_dept_model_summary_shows_team_and_model_names_as_text(home_env, monkeypatch):
    """🎛 부서별 모델 선택의 팀 요약 줄 — 팀 이름과 모델 표시 이름(각 사 목록에서 받은 글)에 태그가 있어도 글자로."""
    import dept_models_ui
    import models_ui

    real_name, real_team = models_ui.model_name, dept_models_ui._team
    monkeypatch.setattr(models_ui, "model_name", lambda key, merged: "<b>x</b>" + real_name(key, merged))
    monkeypatch.setattr(dept_models_ui, "_team",
                        lambda ctx, tid: (lambda t: t.model_copy(update={"name": "<img src=x>" + t.name}))(real_team(ctx, tid)))
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()  # 🏠 메인 — 빌딩 아래 '🎛 부서별 모델 선택'의 첫 부서
    assert not at.exception, at.exception
    lines = [m for m in at.markdown if "⚖️ 비평" in m.value and "팀장" in m.value and m.allow_html]
    assert lines  # 팀마다 한 줄
    for line in lines:
        assert "<b>x</b>" not in line.value and "<img src=x>" not in line.value
        assert line.value.count("&lt;b&gt;x&lt;/b&gt;") == 2 and "&lt;img src=x&gt;" in line.value  # 팀장 모델 · 비평 모델 · 팀 이름
        assert "<small>" in line.value  # 앱이 넣은 태그는 그대로
