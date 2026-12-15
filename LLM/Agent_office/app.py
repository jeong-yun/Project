"""Agent Office 메인 화면 (Streamlit).

실행: streamlit run app.py

화면 구성 (위 → 아래)
  ① 문의 대상  : 기본은 팀장(supervisor). 다른 칸을 고르면 그 에이전트가 supervisor 가 되어 그 아래 팀만 일한다
  ④ 업무 맡기기 : 일이 없을 때는 맨 위에, 업무가 있으면 결과 아래에 둔다
                 팀 업무 양식(예: 주가 전망 — 종목·기간 입력칸) 또는 자유 질문 + '원하는 최종 상태'
  ② 실시간 영역 (작업 중에는 1초마다 자동으로 다시 그림 — 작업은 백그라운드에서 계속된다)
     - 조직도   : 👤 사용자 ↔ supervisor → 전문가들. 칸을 **클릭**하면 그 에이전트를 아래 패널에서 본다
     - 질문 카드 : 질문 + 진행 단계 줄(🎯 요청 정리 → … → 👤 결정)
     - 에이전트 패널 : 고른 에이전트의 상태·맡은 업무·작성 중인 초안·결과 (스크롤 상자), 🖼 이미지 바꾸기
     - 탭       : 📜 전체 진행(모든 단계, 스크롤) / 🎯 브리프·근거 자료(데이터·웹 검색)
  ③ 최종 결과·결정 : 사람이 채택(수정 가능)/반려 → 참여한 에이전트마다 교훈 저장 (결정 없이 버리면 삭제)

진행 중인 업무는 서버에 하나만 있는 저장소(shared_runs)에 두므로 새로 고침·다른 팀 이동·브라우저를 다시 열어도
그대로 보인다. 사이드바 '🔔 진행 중인 업무'에서 모든 팀의 업무를 보고 바로 이동할 수 있고, 끝나면 알림과 탭 제목으로 알려 준다.

화면 로직만 여기 있고, 실제 일은 core/ 에서 한다.
  core/live.py      백그라운드 실행 + 진행 상태(run dict)
  core/workflow.py  LangGraph 워크플로우 (브리프 → 자료 → 분배·초안·검토·통합 → 사람 결정 → 피드백)
  core/agent.py     에이전트 한 명의 LLM 호출 (분배·초안·검토)
"""

import base64
import html
import json
import mimetypes
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

import streamlit as st
from pydantic import ValidationError
from st_click_detector import click_detector

import ask_first_ui
import attach_ui
import board_ui
import building_ui
import career_ui
import command_center_ui
import concept_ui
import design_ui
import dept_models_ui
import education_ui
import frame_ui
import home_ui
import models_ui
import office_ui
import prompt_ui
import run_control_ui
import voice_ui
from core import (
    audio_edit, building, call_monitor, concept, dept_heads, followup, iac_patch, llm_factory, member_models, model_caps,
    model_catalog, model_recs, music, office, progress, step_mode, stock_calc, usage, verification,
)
from core.agent import OrgAgent
from core.feedback import lesson_budget, team_lessons
from core.feedback_sync import withheld_note
from core.avatars import HEAD_FOLDER, AvatarError, has_custom_avatar, office_faces, reset_avatar, save_avatar
from core import scope as team_scope
from core.brief import DesiredState
from core.config import (
    BASE_DIR,
    PROMOTED_SKILL,
    ConfigError,
    list_teams,
    load_env,
    load_skills,
    load_models,
    load_ranks,
    load_settings,
    load_verification,
    parent_map,
    resolve_avatar,
    shared_rules,
    skill_dirs,
    subtree,
    team_org,
    validate_config,
)
from core.harness import REGISTRY as HARNESS_REGISTRY
from core.llm_factory import NoAvailableModelError
from core.live import (
    FOLLOWUP_RUNNING, KIND_LABELS, STAGES, archive_attempt, end_activity, new_run, prepare_resume, quick_hint, recover_followup,
    restore_run, run_members, skipped_stages, stage_of, start_followup, start_run,
)
from core.schemas import AgentAnswer, HumanDecision, OrgNode, TaskField, TaskTemplate, ToolResult
from core.search import WebContext
from core.storage import Storage
from core.tasks import TaskInputError, build_request, store_uploads
from core.exporter import MIME, export_adopted, list_results
from core.route import CATEGORIES, RouteResult, build_route, map_html
from core.workflow import (
    WEB_SEARCH_TOOL, build_office_graph, cleanup_checkpoints, make_checkpointer, restart_from, resume_step,
    resume_with_decision, saved_evidence, saved_quick, stream_office,
)

load_env()
st.set_page_config(page_title="Agent Office", page_icon="🏢", layout="wide")

# ════════════════════════════════════════════════════════════════════
# 설정 읽기
# ════════════════════════════════════════════════════════════════════
try:
    ranks = load_ranks()
    models = load_models()
    settings = load_settings()
    verification_cfg = load_verification()
    teams = list_teams()
    validate_config(ranks, models, teams)
except (ConfigError, ValidationError, FileNotFoundError) as e:
    st.error(f"설정 파일 오류 — config/ 또는 teams/ 의 YAML 을 확인하세요.\n\n{e}")
    st.stop()

ranks_by_id = {r.id: r for r in ranks}
PROVIDER_STATUS = {
    "ok": ("✅", "사용 가능"), "disabled": ("⛔", "비활성"), "no_key": ("⚪", "키 없음"),
    "offline": ("🔌", "서버 꺼짐 (FreeLLMAPI Docker 를 켜세요)"),
    # claude_cli (Claude 구독)
    "not_installed": ("⚪", "Claude CLI 없음 (README 'Claude 구독' 절)"),
    "logged_out": ("🔑", "로그인 필요 — 터미널에서 `claude auth login`"),
}
REFRESH_SEC = 1.0  # 작업 중 화면 자동 갱신 간격
# AGENT_OFFICE_DATA_DIR 환경변수로 저장 위치를 바꿀 수 있다 (테스트·여러 사용자 분리용)
DATA_DIR = Path(os.getenv("AGENT_OFFICE_DATA_DIR") or BASE_DIR / settings.get("storage", {}).get("data_dir", "data"))
# 채택한 결과 파일 저장 폴더 (results/<팀>/). AGENT_OFFICE_RESULTS_DIR 로 바꿀 수 있다
RESULTS_DIR = Path(os.getenv("AGENT_OFFICE_RESULTS_DIR") or BASE_DIR / settings.get("storage", {}).get("results_dir", "results"))
ROUTE_MAP = "route_map"  # team.yaml features 에 있으면 여행 경로 지도를 만든다
MUSIC_TRACK = "music_track"  # team.yaml features 에 있으면 끝난 뒤 Lyria 로 곡을 만들고 편집할 수 있다
MUSIC_CFG = music.music_settings(settings)  # settings.yaml 의 music: (모델·가격·채점·자동 재생성)
# 화면에서 고른 팀원별 모델 — 데이터 폴더의 member_models.json (config/*.yaml 은 바꾸지 않는다)
member_store = member_models.MemberModelStore(DATA_DIR)
# 화면에서 고른 부서장 모델 (비평가·🧭 팀 배정) — 데이터 폴더의 department_models.json (core/dept_heads.py)
dept_store = dept_heads.DeptModelStore(DATA_DIR)

# 고를 수 있는 모델 = yaml + 각 사 목록 API 로 찾은 모델 + 직접 입력한 모델 (core/model_catalog.py)
# 목록은 데이터 폴더 model_catalog.json 에 저장하고, 하루가 지났으면 백그라운드로 새로 받는다 (화면은 기다리지 않음).
# 찾은 모델은 '고를 수 있게'만 된다 — 직급의 기본·대안 모델은 yaml 그대로.
yaml_models = models
CATALOG_CFG = settings.get("model_catalog") or {}
if CATALOG_CFG.get("auto_refresh", True):
    try:
        model_catalog.start_refresh(yaml_models, DATA_DIR)
    except Exception:  # noqa: BLE001 — 목록을 못 받아도 앱은 저장된 목록·yaml 로 그대로
        pass
catalog = model_catalog.merge(yaml_models, DATA_DIR, teams, selector_providers=tuple(
    CATALOG_CFG.get("selector_providers") or model_catalog.SELECTOR_PROVIDERS))
models = catalog.models
# ⭐ 역할별 추천 모델 점검 (config/model_recommendations.yaml — core/model_recs.py): 없는 팀·모델, 그림 역할, 비공개 팀의 무료 모델,
# 상하 규칙(부서장 ≥ 팀장 ≥ …) 위반. 막지 않고 사이드바에 ⚠️ (추천에서 빠진 모델은 다음 후보·직급 기본으로)
REC_WARNINGS = model_recs.check_cached(models, teams, ranks, building.departments([t.id for t in teams], building.load_config()))
usage.set_catalog_prices(lambda: model_catalog.catalog_prices(DATA_DIR))
# 🎛 부서별 모델 선택 (메인·팀 화면 공통 — dept_models_ui.py)
dept_ctx = dept_models_ui.Ctx(teams=teams, ranks=ranks, models=models, merged=catalog, member_store=member_store,
                              dept_store=dept_store, storage=None, status_icons=PROVIDER_STATUS, data_dir=DATA_DIR)
# 모델 능력·사라진 모델 판단에 데이터 폴더(목록·🧪 시험 결과·대체 모델)를 쓴다 (core/model_caps.py)
# → 선택지는 그 일을 못 하는 모델·제공처에서 사라진 모델을 숨기고, 실행 후보는 건너뛴다
model_caps.configure(DATA_DIR)


# ════════════════════════════════════════════════════════════════════
# 저장소 (서버가 켜져 있는 동안 하나만 만들어 재사용: st.cache_resource)
# ════════════════════════════════════════════════════════════════════
@st.cache_resource
def get_checkpointer():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return make_checkpointer(DATA_DIR / "checkpoints.db")


def delete_thread(run_id: str) -> None:
    """LangGraph 체크포인트(대기 상태)도 함께 지운다."""
    try:
        get_checkpointer().delete_thread(run_id)
    except Exception:  # noqa: BLE001 — 체크포인터 종류에 따라 미지원일 수 있음
        pass


@st.cache_resource
def get_storage() -> Storage:
    storage = Storage(DATA_DIR / settings.get("storage", {}).get("db_file", "runs.db"))
    # 앱 시작 시: 사람 결정 없이 남은 오래된 실행(피드백 없는 불필요 기록)과 완료·고아 체크포인트 정리
    hours = settings.get("storage", {}).get("purge_undecided_after_hours", 1)
    for run_id in storage.purge_undecided(hours):
        delete_thread(run_id)
    if (DATA_DIR / "checkpoints.db").exists():
        try:
            cleanup_checkpoints(get_checkpointer(), storage.undecided_run_ids())
        except Exception:  # noqa: BLE001 — 체크포인트 정리가 실패해도 앱 시작을 막지 않는다
            pass
    return storage


storage = get_storage()
dept_ctx.storage = storage
# 나뉜 팀(예: 여행 → 국내·해외)은 옛 팀 id 의 지난 업무·교훈·사용량을 읽을 때 이어 붙인다 (DB 는 그대로)
storage.set_team_links({t.id: (t.legacy.team, t.legacy.match) for t in teams if t.legacy})
DECIDED = ("adopted", "rejected")
# 모델 호출마다 토큰·추정 비용을 저장소에 기록 (🏠 메인 화면) — 화면에서 고친 가격이 가격표보다 우선
usage.set_sink(storage.record_usage)
usage.set_price_overrides(storage.price_overrides)


@st.cache_resource
def shared_runs() -> dict:
    """{(팀 id, 문의 대상 id): run} — 브라우저 세션이 아니라 서버에 하나만 둔다.

    그래서 새로 고침·브라우저 다시 열기·다른 탭에서도 진행 중인 업무가 그대로 보인다 (혼자 쓰는 로컬 앱 전제).
    서버를 다시 켜면 저장소에 남은 '결정 대기' 실행을 되살린다 (체크포인트가 파일에 있어 결정으로 이어서 재개 가능).
    """
    runs = {}
    for row in storage.list_runs(limit=200):  # 최신 순 → 같은 칸이면 최신 것만
        if row["status"] in ("awaiting_human", FOLLOWUP_RUNNING):  # 💬 추가 질문 중에 꺼졌으면 결정 대기로 되돌린다
            if row["status"] == FOLLOWUP_RUNNING:
                storage.set_status(row["id"], "awaiting_human")
            row = {**row, "team_id": storage.team_for(row["team_id"], row["question"])}  # 옛 팀 id → 지금 팀
            if (row["team_id"], row["root_id"]) not in runs:
                turns, problem = saved_followups(row["id"])  # 💬 수정 대화 — 수정본이 다시 채택 후보가 된다
                quick = saved_quick(get_checkpointer(), row["id"])  # ⚡ 빠른 답이었으면 그대로 (팀장만 참여)
                run = runs[(row["team_id"], row["root_id"])] = restore_run(row, turns, quick)
                if problem:
                    run["followup_error"] = problem
    return runs


def saved_followups(run_id: str) -> tuple[list[followup.FollowupTurn], str]:
    """실행 기록에 남은 💬 수정 대화. (대화, 읽지 못했으면 화면에 보일 이유) — 읽지 못해도 업무는 열린다."""
    try:
        return followup.load_turns(storage.get_followups(run_id)), ""
    except ValueError:
        return [], "저장된 수정 대화를 읽지 못했습니다 (앱이 바뀌어 기록 모양이 다릅니다) — 원래 결과는 그대로 채택·반려할 수 있습니다."


runs = shared_runs()
for _r in list(runs.values()):  # 답하던 스레드가 사라진 💬 추가 질문 (끊긴 상태로 남지 않게)
    if recover_followup(_r):
        storage.set_status(_r["run_id"], "awaiting_human")


def is_running(run: dict | None) -> bool:
    return bool(run and (not run["done"] or run.get("post_busy")))  # 지도 만드는 중에도 자동 갱신


def run_state(run: dict) -> tuple[bool, bool]:
    return run["done"], run.get("post_busy", False)


# 이번에 화면 전체를 그리기 시작할 때의 업무 상태 — watch_run_state 가 쓴다.
# 1초 자동 갱신은 진행 영역(fragment)만 다시 실행하므로 이 줄을 지나지 않는다 → 그때는 표시가 꺼져 있다
drawn_states = {_r["run_id"]: run_state(_r) for _r in runs.values()}
st.session_state["ao_full_pass"] = True


def discard_run(run: dict) -> None:
    """피드백 없이 버리는 실행 — 저장소와 체크포인트에서 삭제."""
    storage.delete_run(run["run_id"])
    delete_thread(run["run_id"])
    shutil.rmtree(DATA_DIR / "music" / run["run_id"], ignore_errors=True)  # 음악 팀: 채택 전 만든 곡·편집 버전


# ════════════════════════════════════════════════════════════════════
# 사이드바: 팀 / 모델 상태 / 검증 설정
# ════════════════════════════════════════════════════════════════════
team_names = {t.id: t.name for t in teams}
teams_by_id = {t.id: t for t in teams}
# 부서 → 팀 (config/departments.yaml) — 🏢 부서 업무 화면은 부서 하나를 고르고, 그 안의 '지금 보는 팀'(TEAM_KEY)이 일을 맡는다
DEPT_CFG = building.load_config()
depts = building.departments([t.id for t in teams], DEPT_CFG)
dept_by_id = {d.id: d for d in depts}
dept_of_team = {tid: d.id for d in depts for tid in d.teams}
# TEAM_KEY = 지금 보는 팀 (위젯 아님 — 부서장 배정·업무 선택·사무실 클릭이 바꾼다), DEPT_KEY = 고른 부서 (사이드바)
TEAM_KEY, DEPT_KEY, HISTORY_KEY = "team_pick", "dept_pick", "history_open"


VIEW_KEY, HOME, DEPT_VIEW = "view", "home", "dept"
OLD_TEAM_VIEW = "team"  # 예전 '🏢 팀 업무' 주소(?view=team) — 부서 업무 화면으로 연다
FREE_FORM = "free"  # 업무 선택의 '💬 자유 질문'
HEAD_TASK = "head"  # 부서 업무 목록의 '👔 부서장에게 맡기기' (기본)


def task_key(dept_id: str) -> str:
    """부서 업무 목록 선택 — 값은 HEAD_TASK 또는 '팀 id:업무 id' ('팀 id:free' = 그 팀 자유 질문)."""
    return f"dept_task_{dept_id}"


def first_task(team_id: str) -> str:
    t = teams_by_id[team_id]
    return f"{team_id}:{t.tasks[0].id if t.tasks else FREE_FORM}"


def set_team(team_id: str) -> None:
    """지금 보는 팀을 바꾼다 (콜백·화면 이동 전용). 부서도 그 팀의 부서로."""
    st.session_state[TEAM_KEY] = team_id
    st.session_state[DEPT_KEY] = dept_of_team[team_id]


def go_to_run(run: dict) -> None:
    """사이드바 '진행 중인 업무'를 누르면 그 업무의 부서·팀·문의 대상으로 이동 (위젯이 그려지기 전에 실행되는 콜백)."""
    st.session_state[VIEW_KEY] = DEPT_VIEW
    set_team(run["team_id"])
    st.session_state[f"target_{run['team_id']}"] = run["root_id"]


def go_to_team(team: str, question: str = "", start: bool = False) -> None:
    """메인의 팀 줄·범위 밖 안내·부서장 배정 — 그 팀이 있는 부서 업무 화면으로.

    start (부서장 '▶ 바로 맡기기')면 업무 목록은 '👔 부서장에게 맡기기' 그대로 (요청은 부서장 입력칸에 남아 있다),
    question 만 있으면 그 팀 '💬 자유 질문'에 채워 두고, 둘 다 없으면 그 팀의 첫 업무를 골라 둔다."""
    st.session_state[VIEW_KEY] = DEPT_VIEW
    set_team(team)
    if start:
        st.session_state[task_key(dept_of_team[team])] = HEAD_TASK
    elif question:
        st.session_state[task_key(dept_of_team[team])] = f"{team}:{FREE_FORM}"
        st.session_state["q_text"] = question
    else:
        st.session_state[task_key(dept_of_team[team])] = first_task(team)


def go_to_dept(dept_id: str, question: str = "", auto: bool = False) -> None:
    """부서 업무 화면 열기 (콜백·apply_nav) — 업무 목록은 '👔 부서장에게 맡기기'. question 이 있으면 부서장 입력칸에, auto 면 곧바로 배정."""
    st.session_state[VIEW_KEY] = DEPT_VIEW
    st.session_state[DEPT_KEY] = dept_id
    st.session_state[task_key(dept_id)] = HEAD_TASK
    building_ui.prepare_desk(dept_id, question, auto)


def short(text: str, n: int = 38) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "…"


def run_title(run: dict) -> str:
    info = run.get("concept") or {}
    return info.get("title") or run["question"]


# ════════════════════════════════════════════════════════════════════
# 🏠 메인 화면 (모델별 토큰·추정 비용, API 키별 내역) ↔ 🏢 팀 업무 화면
# ════════════════════════════════════════════════════════════════════
if st.query_params.get("view") == board_ui.BOARD_VIEW:
    # 📺 전체 화면 보드 (TV·키오스크) — 사이드바·메뉴 없이 보드만 (board_ui.py)
    board_ui.render_board_page(models, settings, DATA_DIR)
    st.stop()
building_ui.apply_nav(go_to_team, go_to_dept)  # 🏙 빌딩에서 누른 팀 방·부서·로비 (위젯을 그리기 전에 처리해야 함)
if VIEW_KEY not in st.session_state:  # 주소창의 ?view= 를 먼저 본다 (기본은 메인, 예전 ?view=team 도 부서 화면)
    st.session_state[VIEW_KEY] = DEPT_VIEW if st.query_params.get("view") in (DEPT_VIEW, OLD_TEAM_VIEW) else HOME
elif st.session_state[VIEW_KEY] == OLD_TEAM_VIEW:  # 예전 값이 남은 세션 → 부서 업무 화면
    st.session_state[VIEW_KEY] = DEPT_VIEW
with st.sidebar:
    view = st.radio("화면", [HOME, DEPT_VIEW], format_func={HOME: "🏠 메인", DEPT_VIEW: "🏢 부서 업무"}.get,
                    horizontal=True, key=VIEW_KEY)
    if REC_WARNINGS:
        with st.expander(f"⚠️ ⭐ 추천 모델 점검 {len(REC_WARNINGS)}건"):
            st.caption("config/model_recommendations.yaml 이 설정·규칙과 어긋납니다 — 어긋난 추천은 다음 후보·직급 기본으로 씁니다.")
            st.markdown("\n".join(f"- {w}" for w in REC_WARNINGS))
st.query_params["view"] = view
if view == HOME:
    home_open = [r for r in runs.values() if r["status"] not in DECIDED and r["team_id"] in team_names]
    home_ui.render(storage, models, home_open, team_names, go_to_team, settings=settings, data_dir=DATA_DIR,
                   teams=teams, ranks=ranks, dept_models=dept_ctx, go_to_dept=go_to_dept)
    st.stop()


def open_run_of(tid: str) -> dict | None:
    """이 팀의 지금 업무 (진행 중 → 결정 대기 → 결정까지 끝났지만 아직 닫지 않은 것 순, 같은 순위면 최근)."""
    mine = [r for (t, _), r in runs.items() if t == tid]
    return max(mine, key=lambda r: (not r["done"], r["status"] not in DECIDED, r["started_at"]), default=None)


with st.sidebar:
    st.markdown("### 부서 선택")
    if DEPT_KEY not in st.session_state:
        # 주소창의 ?dept= · ?team= (예전 팀 주소) 을 먼저 본다 — 새로 고침해도 보던 부서·팀이 그대로 열린다
        wanted_team = next((t for t in (st.session_state.get(TEAM_KEY), st.query_params.get("team"),
                                        settings.get("default_team")) if t in dept_of_team), None)
        wanted_dept = st.query_params.get("dept")
        st.session_state[DEPT_KEY] = (wanted_dept if wanted_dept in dept_by_id
                                      else dept_of_team[wanted_team] if wanted_team else depts[0].id)
        if wanted_team and dept_of_team[wanted_team] == st.session_state[DEPT_KEY]:
            st.session_state[TEAM_KEY] = wanted_team
    dept_id = st.selectbox("부서", [d.id for d in depts], key=DEPT_KEY, label_visibility="collapsed",
                           format_func=lambda d: f"{dept_by_id[d].emoji} {dept_by_id[d].name}")
    dept = dept_by_id[dept_id]
    if st.session_state.get(TEAM_KEY) not in dept.teams:
        # 부서를 바꿨으면 그 부서에서 일하는 중인 팀부터 (없으면 부서에 먼저 적힌 팀)
        busy = [t for t in dept.teams if (r := open_run_of(t)) and r["status"] not in DECIDED]
        st.session_state[TEAM_KEY] = (busy or dept.teams)[0]
    team_id = st.session_state[TEAM_KEY]
    TASK_KEY = task_key(dept_id)
    TEAM_PICKS = [f"{team_id}:{x.id}" for x in teams_by_id[team_id].tasks] + [f"{team_id}:{FREE_FORM}"]
    if st.session_state.get(TASK_KEY, HEAD_TASK) not in (HEAD_TASK, *TEAM_PICKS):
        st.session_state[TASK_KEY] = HEAD_TASK  # 다른 팀 업무가 골라져 있으면(사무실에서 다른 팀을 누름 등) 부서장 창구로
    st.query_params["dept"] = dept_id
    st.query_params["team"] = team_id
    team = teams_by_id[team_id]
    dept_head_info = dept_heads.head_of(dept)
    st.caption(f"{dept.description}  \n👔 {dept_head_info.name} · 팀 {len(dept.teams)}개: "
               + " · ".join(team_names[t] for t in dept.teams))

    # 모든 부서의 진행 중·결정 대기 업무 — 다른 부서를 보고 있어도 여기서 확인하고 바로 이동
    open_runs = [r for r in runs.values() if r["status"] not in DECIDED and r["team_id"] in team_names]
    if open_runs:
        st.markdown("### 🔔 진행 중인 업무")
        for r in sorted(open_runs, key=lambda r: r["started_at"], reverse=True):
            state = "💬 추가 질문 중" if r["status"] == FOLLOWUP_RUNNING else "⏳ 진행 중" if not r["done"] else ("⚠️ 오류" if r["error"] else
                                                       step_mode.wait_label(r) if r["status"] == "step_check" else "👤 결정 대기")
            where = dept_by_id[dept_of_team[r["team_id"]]]
            st.button(f"{state} · {where.emoji} {team_names[r['team_id']]}\n\n{short(run_title(r))}", key=f"go_{r['run_id']}",
                      on_click=go_to_run, args=(r,), width="stretch")

    # 유료 키를 아끼거나 키가 없을 때: 유료 provider 를 모두 끄고 FreeLLMAPI 무료 모델만 쓴다
    base_models = models  # 팀원 모델 선택 규칙은 '무료만' 토글과 상관없이 원래 설정으로 판단한다
    if st.toggle("🆓 무료 모델만 사용", key="free_only", help="FreeLLMAPI(무료 티어) 모델만 사용합니다. 무료 모델은 하루 호출 한도가 작습니다."):
        models = llm_factory.free_only(models)
        dept_ctx.runtime_models = models  # '고른 모델 꺼짐' 표시는 지금 쓰는 설정으로
        if llm_factory.provider_status(models).get("freellm") != "ok":
            st.warning("FreeLLMAPI 가 꺼져 있거나 키가 없습니다. README 의 '무료 모델' 절을 확인하세요.")

    # 개념 편집 팀: 카탈로그(GitHub CS 저장소) 위치·git 상태
    is_concept = concept_ui.CONCEPT_FEATURE in team.features
    concept_ctx = concept_ui.sidebar(settings) if is_concept else None
    is_design = design_ui.FEATURE in team.features  # 설계 팀: 최종 JSON → 도면(+3D) (design_ui.py)
    is_career = career_ui.FEATURE in team.features  # 포트폴리오·자소서 팀: 최종 답변 → .md · .docx · .hwpx (career_ui.py)
    is_edu = education_ui.FEATURE in team.features  # 교육부: 📚 내 과목 · 퀴즈 채점 · 과목 저장 (education_ui.py)
    is_voice = voice_ui.FEATURE in team.features  # 노래·말 음색 변환 팀: 맡기기 전 목소리 사용 확인 · 점검 표 · 맞춤 실행 파일 (voice_ui.py)
    edu_ctx = education_ui.Ctx(DATA_DIR, models, teams_by_id, TASK_KEY, TEAM_KEY)

    # 결과 기록은 부서 단위로 모아 본다 — 팀 필터는 선택 (팀이 둘 이상인 부서만)
    HIST_FILTER_KEY = f"hist_team_{dept_id}"
    rec_teams = dept.teams
    if len(dept.teams) > 1:
        only = st.selectbox("🗂 기록 팀 필터", ["", *dept.teams], key=HIST_FILTER_KEY,
                            format_func=lambda t: "부서 전체" if not t else team_names[t])
        rec_teams = [only] if only else dept.teams

    # 지난 업무 (사람이 채택·반려한 것) — 누르면 내용·결정·교훈을 창으로 본다
    hist_rows = {r["id"]: r for tid in rec_teams for r in storage.list_runs(tid, limit=30) if r["status"] in DECIDED}
    history = sorted(hist_rows.values(), key=lambda r: r["created_at"], reverse=True)[:12]
    with st.expander(f"🕘 지난 업무 ({len(history)})"):
        for r in history:
            mark = "✅" if r["status"] == "adopted" else "❌"
            tag = f"{team_names.get(storage.team_for(r['team_id'], r['question']), r['team_id'])} · " if len(rec_teams) > 1 else ""
            if st.button(f"{mark} {r['created_at'][5:16].replace('T', ' ')} · {tag}{short(r['question'], 30)}",
                         key=f"hist_{r['id']}", width="stretch"):
                st.session_state[HISTORY_KEY] = r["id"]
        if not history:
            st.caption("아직 결정한 업무가 없습니다.")

    # 채택해서 저장한 결과 파일 — 내려받기 (부서의 팀 폴더 + 나뉘기 전 옛 팀 폴더, 파일은 옮기지 않음)
    folders = list(dict.fromkeys([*rec_teams, *(teams_by_id[t].legacy.team for t in rec_teams if teams_by_id[t].legacy)]))
    saved = sorted({p for f in folders for p in list_results(RESULTS_DIR, f, limit=10)},
                   key=lambda p: p.stat().st_mtime, reverse=True)[:10]
    with st.expander(f"📂 저장된 결과 파일 ({len(saved)})"):
        st.caption("채택한 결과는 " + " · ".join(f"`{RESULTS_DIR.name}/{t}/`" for t in rec_teams) + " 폴더에 저장됩니다.")
        for path in saved:
            # 긴 이름은 앞(날짜·질문)과 끝(_지도·_자기소개서 같은 종류)을 함께 보이게
            stem = path.stem if len(path.stem) <= 34 else f"{path.stem[:16]}…{path.stem[-14:]}"
            st.download_button(
                {".html": "🗺 ", ".mp3": "🎵 ", ".docx": "📝 ", ".hwpx": "📝 ", ".zip": "🎁 "}.get(path.suffix, "📄 ") + stem + path.suffix,
                data=path.read_bytes(), file_name=path.name,
                mime=MIME.get(path.suffix, "text/markdown"), key=f"dl_{path.parent.name}/{path.name}", width="stretch",
            )

    # 모델·검증 설정 — 평소에는 접어 두고 한 줄 요약만
    provider_states = llm_factory.provider_status(models)
    usable = sum(s == "ok" for s in provider_states.values())
    with st.expander(f"⚙️ 모델·검증 상태 (사용 가능 {usable}/{len(provider_states)})"):
        for provider, status in provider_states.items():
            icon, text = PROVIDER_STATUS[status]
            st.markdown(f"{icon} {provider} — {text}")
        st.caption("사용할 수 없는 provider 는 config/models.yaml 의 대안(fallback) 모델로 대체됩니다. "
                   "유료 키가 모두 안 되면 마지막에 freellm(무료 모델)으로 넘어갑니다. "
                   "claude_cli = Claude 구독(팀장) — 한도는 내가 쓰는 Claude 와 공유하며, 한도에 걸리면 30분간 대안 모델을 씁니다.")
        critic = verification_cfg.get("critic", {})
        st.caption(
            f"⚖️ 비평가: {'켜짐' if critic.get('enabled', True) else '꺼짐'} "
            f"({'최종 통합만' if critic.get('scope', 'final') == 'final' else '모든 검토'}, 자가 교정 최대 {critic.get('max_self_corrections', 1)}회)"
            " — 비평은 이 팀 부서의 👔 부서장이 합니다 (모델: 본문 '🎛 부서별 모델 선택')"
        )
        validators = team.harness.validators
        st.caption(
            "🧪 하네스: " + (", ".join(f"{v}({HARNESS_REGISTRY[v].description})" for v in validators) if validators else "없음")
        )
        skill_files = sorted(p.stem for d in skill_dirs(team_id) for p in d.glob("*.md"))
        if shared_rules(team_id, "skill") and PROMOTED_SKILL not in skill_files:  # knowledge/ 에 올린 고정 규칙
            skill_files.append(PROMOTED_SKILL)
        st.caption("📚 팀 스킬: " + (", ".join(skill_files) if skill_files else "없음"))
        if catalog.yaml_missing:
            st.caption("📐 model_tiers 에 없어 이름으로 강도를 추정한 모델: " + ", ".join(catalog.yaml_missing)
                       + " — config/models.yaml 의 알맞은 줄에 넣으면 그 값을 씁니다.")

    # 모델 목록 — 각 사 목록에서 찾은 새 모델(🆕)·사라진 모델(⚠️), 직접 입력(🧪 연결 시험), 강도(급) 고르기
    models_ctx = models_ui.Ctx(models=models, yaml_models=yaml_models, merged=catalog, data_dir=DATA_DIR)
    with st.expander("🧩 모델 목록 · 직접 입력"):
        models_ui.render(models_ctx, "side")
    models_ui.removed_notice(models_ctx)  # 제공처에서 사라진 기본 모델 — 세션당 한 번 ⚠️

org = team_org(team, ranks)
nodes = {n.id: n for n in org.walk()}
parents = parent_map(org)
LEGACY_ID = team.legacy.team if team.legacy else None  # 나뉘기 전 옛 팀 — 팀원 모델 선택을 물려받는다
member_choices = member_store.load(team_id, LEGACY_ID)
# 저장된 선택 중 제공처에서 사라졌거나 팀 업무를 못 하는 모델 → 저장값은 그대로 두고 이번엔 대체 모델·기본(다음 후보)으로 (경고 표시)
member_choices, choice_issues = model_caps.check_choices(member_choices, model_caps.TEAM_WORK)
choice_issue_of = {i.node_id: i for i in choice_issues}
runtime_states = llm_factory.provider_status(models)
# 에이전트별 모델 후보 (팀원 모델 선택 반영 — 아무도 안 골랐으면 ⭐ 추천 → 직급 설정). 조직도·에이전트 패널 표시용
# 추천은 '지금 쓸 수 있는 첫 모델'로 보여 준다 (runtime_states — 맡길 때 workflow 도 같은 기준으로 상하 규칙을 맞춘다)
member_plans = member_models.plan(org, models, team, member_choices, runtime_states)
member_chains = {nid: member_models.member_rank_models(p, models, team) for nid, p in member_plans.items()}
# 이 팀이 속한 부서와 부서장 — 부서장이 이 팀의 ⚖️ 비평가 (core/dept_heads.py)
dept_head = dept_head_info


def chosen_off(node_id: str) -> tuple[str, str] | None:
    """(모델, 이유) — 사람이 고른(또는 규칙으로 낮춘) 모델을 지금 쓸 수 없을 때. 기본 팀원이거나 쓸 수 있으면 None."""
    p = member_plans[node_id]
    if not (p.choice or p.limited):
        return None
    provider, model = member_models.split_key(p.effective)
    reason = llm_factory.STATUS_REASONS.get(runtime_states.get(provider, "no_key"), "")
    return (model, reason) if reason else None


def name_of(node_id: str) -> str:
    node = nodes[node_id]
    return node.name or ranks_by_id[node.rank].name


class TeamInfo:
    """부서의 팀 하나 — 🏢 부서 사무실·🗂 부서 조직도에 그 팀 팀원 전원을 그릴 때 쓴다 (지금 보는 팀이 아니어도)."""

    def __init__(self, t):
        self.team, self.id = t, t.id
        self.org = org if t.id == team_id else team_org(t, ranks)
        self.nodes = {n.id: n for n in self.org.walk()}
        self.parents = parent_map(self.org)
        if t.id == team_id:
            self.plans, self.chains = member_plans, member_chains
        else:
            choices = model_caps.check_choices(member_store.load(t.id, t.legacy.team if t.legacy else None), model_caps.TEAM_WORK)[0]
            self.plans = member_models.plan(self.org, models, t, choices, runtime_states)
            self.chains = {nid: member_models.member_rank_models(p, models, t) for nid, p in self.plans.items()}

    def name(self, node_id: str) -> str:
        node = self.nodes[node_id]
        return node.name or ranks_by_id[node.rank].name

    def off(self, node_id: str) -> tuple[str, str] | None:
        """chosen_off 와 같은 판단 — 이 팀 팀원 기준."""
        p = self.plans[node_id]
        if not (p.choice or p.limited):
            return None
        provider, model = member_models.split_key(p.effective)
        reason = llm_factory.STATUS_REASONS.get(runtime_states.get(provider, "no_key"), "")
        return (model, reason) if reason else None

    def view(self, run: dict | None, active: set[str] | None) -> office.TeamView:
        return office.TeamView(
            team_id=self.id, team_name=self.team.name, org=self.org, names={n: self.name(n) for n in self.nodes},
            ranks={nid: (n.rank, ranks_by_id[n.rank].name) for nid, n in self.nodes.items()},
            specialties={nid: n.specialty for nid, n in self.nodes.items()}, parents=self.parents, run=run, active_ids=active,
            blocked={nid: f"{o[0]} — {o[1]}" for nid in self.nodes if (o := self.off(nid))},
            faces=office_faces(self.id, self.nodes),
        )


dept_infos = {tid: TeamInfo(teams_by_id[tid]) for tid in dept.teams}


def dept_run_of(tid: str) -> tuple[dict | None, set[str] | None]:
    """부서 사무실·조직도에 보일 팀의 업무와 참여자 — 지금 보는 팀은 고른 문의 대상의 업무, 다른 팀은 그 팀의 지금 업무."""
    run = runs.get(run_key) if tid == team_id else open_run_of(tid)
    if tid == team_id:
        return run, active_ids
    return run, (run_members(dept_infos[tid].org, run["root_id"], run) if run else None)


# 🏢 픽셀 사무실·🖥️ 커맨드 센터가 쓰는 팀 정보 (office_ui.py · command_center_ui.py)
office_ctx = office_ui.OfficeCtx(
    team_id=team_id, team_name=team.name, org=org, names={nid: name_of(nid) for nid in nodes},
    ranks={nid: (n.rank, ranks_by_id[n.rank].name) for nid, n in nodes.items()},
    specialties={nid: n.specialty for nid, n in nodes.items()}, parents=parents,
    blocked={nid: f"{off[0]} — {off[1]}" for nid in nodes if (off := chosen_off(nid))},
    models={nid: ("⭐ " if p.recommended and not p.chosen_on_chain else "") + member_models.split_key(p.effective)[1]
            for nid, p in member_plans.items()},
    storage=storage, runs=runs, settings=settings, data_dir=DATA_DIR, go_to_run=go_to_run,
    web=WEB_SEARCH_TOOL in team.tools,
    # 터미널의 '그 밖의 한 줄'도 자유 질문처럼 범위 확인 → 범위 밖이면 맞는 팀으로 보내기 (아래 함수들은 부를 때 찾는다)
    scope_check=lambda q: cc_scope_check(q), redirect=lambda tid, q, d: cc_redirect(tid, q, d),
)


# ⏱ 호출 모니터·⏭ 다른 모델로·✏️ 고쳐 다시·🔀 단계 확인 (run_control_ui.py)
rc_ctx = run_control_ui.Ctx(
    team_id=team_id, team=team, org=org, base_models=base_models, names={nid: name_of(nid) for nid in nodes},
    label=lambda key: models_ui.option_label(key, runtime_states, PROVIDER_STATUS, catalog), member_choices=member_choices,
    stall_sec=float((settings.get("call_monitor") or {}).get("stall_sec") or call_monitor.STALL_SEC),
)


# 📊 진행률·남은 시간 (core/progress.py) — 조직도·설정·지난 기록으로 추정
PROGRESS_CRITIC = verification.critic_settings(verification_cfg, team.verification)
PROGRESS_CRITIC_MODEL = member_models.model_key(
    dept_heads.critic_plan(models, team, member_chains, org.id, dept_head, dept_store.get(dept.id)).chain.primary)


def run_progress(run: dict | None) -> progress.Estimate | None:
    """이번 실행(또는 💬 추가 질문)의 진행률·남은 시간 추정. 진행 중이 아니면 None."""
    if not run or run["done"]:
        return None
    rid = run["run_id"]
    round_ = call_monitor.control(rid).round
    recs = [r for r in call_monitor.calls(rid) if r.round == round_]
    hints = run.get("progress_hints") or {}
    plan = progress.Plan(
        org=org, root_id=run["root_id"], node_models={nid: p.effective for nid, p in member_plans.items()},
        critic_model=PROGRESS_CRITIC_MODEL, utility_model=member_models.model_key(models.utility.primary),
        critic_enabled=bool(PROGRESS_CRITIC.get("enabled")), critic_scope=PROGRESS_CRITIC.get("scope", "final"),
        max_self_corrections=int(PROGRESS_CRITIC.get("max_self_corrections") or 0),
        harness=bool(team.harness.validators or run.get("extra_validators")), max_retries=team.harness.max_retries,
        # ⚡ 빠른 답은 요청 정리·검색어를 모델로 하지 않는다 (hints 는 팀 전체 방식 기준 — '👥 팀 전체로 다시'에서 그대로 쓴다)
        brief=hints.get("brief", run.get("brief") is None) and not run.get("quick"),
        web=hints.get("web", False) and not run.get("quick"), step_mode=bool(run.get("step_mode")), quick=bool(run.get("quick")),
        concurrency=settings.get("llm_concurrency") or {},
    )
    return progress.estimate(plan, run, recs, progress.history(team_id, storage.monitor_history))


rc_ctx.progress = run_progress


def save_monitor(run: dict) -> None:
    """⏱ 호출 기록·개입 기록·이전 시도를 실행과 함께 저장 (🕘 지난 업무에서 다시 봄). 실패해도 업무는 계속."""
    try:
        data = call_monitor.merge_saved(storage.get_monitor(run["run_id"]), call_monitor.dump(run["run_id"]))
        storage.save_monitor(run["run_id"], {**data, "attempts": run_control_ui.serialize_attempts(run)})
    except Exception:  # noqa: BLE001
        pass


def make_graph():
    return build_office_graph(
        org, ranks, team, models, settings, verification_cfg, storage=storage, checkpointer=get_checkpointer(),
        # 맡기는 순간의 선택으로 고정 — 진행 중에 바꿔도 이번 업무는 그대로. 사라진·못 하는 모델은 대체·기본으로 (core/model_caps.py)
        member_models=model_caps.check_choices(member_store.load(team_id, LEGACY_ID), model_caps.TEAM_WORK)[0],
        dept_head=dept_head, head_choice=dept_store.get(dept.id),  # 비평가 = 이 부서장 (맡기는 순간의 모델)
    )


# ════════════════════════════════════════════════════════════════════
# 이미지
# ════════════════════════════════════════════════════════════════════
@st.cache_data
def image_data_uri(path: str, mtime: float) -> str:
    """이미지를 HTML 에 바로 넣을 수 있는 data URI 로 (파일이 바뀌면 mtime 이 달라져 다시 읽음)."""
    ext = Path(path).suffix.lstrip(".").replace("jpg", "jpeg")
    return f"data:image/{ext};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def avatar_path(node_id: str, working: bool = False) -> Path | None:
    node = nodes[node_id]
    return resolve_avatar(team_id, ranks_by_id[node.rank], working, node)


def avatar_for_chat(node_id: str, working: bool = False) -> str:
    path = avatar_path(node_id, working)
    return str(path) if path else ranks_by_id[nodes[node_id].rank].emoji


# ════════════════════════════════════════════════════════════════════
# 조직도 (HTML/CSS 트리) — 칸을 클릭하면 그 에이전트를 아래 패널에서 본다
#   click_detector: HTML 안의 <a id="..."> 를 누르면 그 id 를 돌려주는 작은 컴포넌트 (st-click-detector)
#   iframe 안에 그려지므로 색은 밝은/어두운 테마 모두에서 보이도록 카드에 직접 지정한다
# ════════════════════════════════════════════════════════════════════
CHART_CSS = """
<style>
body{margin:0;font-family:'Source Sans Pro','Malgun Gothic',sans-serif}
.ao-org{display:flex;align-items:flex-start;gap:14px;overflow-x:auto;padding:14px 8px 8px;
        border:2px dashed rgba(127,127,127,.45);border-radius:14px}
.ao-user{flex:0 0 auto;text-align:center;margin-top:14px;background:#fff;color:#172B4D;border-radius:12px;padding:6px 10px}
.ao-user .ao-face{font-size:40px;line-height:1}
.ao-arrow{flex:0 0 auto;font-size:26px;margin-top:34px;color:#8993A4}
.ao-tree{flex:1 0 auto}
.ao-tree ul{position:relative;display:flex;justify-content:center;margin:0;padding:18px 0 0 0}
.ao-tree>ul{padding-top:0}
.ao-tree li{list-style:none;position:relative;text-align:center;padding:18px 5px 0 5px}
.ao-tree li::before,.ao-tree li::after{content:'';position:absolute;top:0;right:50%;width:50%;height:18px;border-top:2px solid #A5ADBA}
.ao-tree li::after{right:auto;left:50%;border-left:2px solid #A5ADBA}
.ao-tree li:only-child::before,.ao-tree li:only-child::after{display:none}
.ao-tree li:only-child{padding-top:0}
.ao-tree li:first-child::before,.ao-tree li:last-child::after{border:0 none}
.ao-tree li:last-child::before{border-right:2px solid #A5ADBA;border-radius:0 6px 0 0}
.ao-tree li:first-child::after{border-radius:6px 0 0 0}
.ao-tree ul ul::before{content:'';position:absolute;top:0;left:50%;height:18px;border-left:2px solid #A5ADBA}
a.ao-link{text-decoration:none;color:inherit}
.ao-node{display:inline-block;min-width:104px;max-width:140px;padding:8px 6px;border-radius:12px;cursor:pointer;
         border:2px solid #DFE1E6;background:#fff;color:#172B4D;transition:transform .1s}
.ao-node:hover{transform:translateY(-2px);border-color:#4C9AFF}
.ao-node img{width:52px;height:52px;border-radius:50%;object-fit:cover}
.ao-node .ao-emoji{font-size:40px;line-height:52px}
.ao-node .ao-name{font-weight:700;font-size:.88rem;margin-top:2px}
.ao-node .ao-meta{font-size:.7rem;color:#6B778C}
.ao-node.ao-focus{border-color:#4C9AFF;box-shadow:0 0 0 3px rgba(76,154,255,.35)}
.ao-node.ao-dim{opacity:.4}
.ao-node.ao-st-working{border-color:#FFAB00;animation:ao-pulse 1.2s ease-in-out infinite}
.ao-badge{display:inline-block;margin-top:4px;padding:2px 8px;border-radius:999px;font-size:.7rem;font-weight:600}
.ao-b-working{background:#FFF0B3;color:#7A5200}
.ao-b-done{background:#E3FCEF;color:#006644}
.ao-b-revise{background:#DEEBFF;color:#0747A6}
.ao-b-wait{background:#EBECF0;color:#42526E}
.ao-dots i{display:inline-block;width:5px;height:5px;margin-left:3px;border-radius:50%;background:currentColor;
           animation:ao-blink 1.4s infinite both}
.ao-dots i:nth-child(2){animation-delay:.2s}.ao-dots i:nth-child(3){animation-delay:.4s}
.ao-hint{font-size:.75rem;color:#8993A4;margin:4px 0 0 4px}
.ao-team{display:table;margin:0 auto 3px;padding:1px 8px;border-radius:6px;font-size:.72rem;font-weight:700;background:#E9F2FF;color:#0C66E4}
.ao-node.ao-head{border-color:#8270DB;background:#F3F0FF}
@keyframes ao-pulse{0%,100%{box-shadow:0 0 0 0 rgba(255,171,0,.5)}50%{box-shadow:0 0 0 6px rgba(255,171,0,0)}}
@keyframes ao-blink{0%,80%,100%{opacity:.2}40%{opacity:1}}
</style>
"""
DOTS = "<span class='ao-dots'><i></i><i></i><i></i></span>"
NODE_LINK = "node:"  # 조직도 칸 링크 id 접두어


def node_html(info: TeamInfo, node: OrgNode, statuses: dict, focus: str, active_ids: set | None, lessons: dict) -> str:
    """조직도 칸 하나 — 링크 id 는 'node:팀 id/팀원 id' (부서 조직도라 팀마다 팀원 id 가 겹친다)."""
    state, label = statuses.get(node.id, (None, ""))
    path = resolve_avatar(info.id, ranks_by_id[node.rank], state == "working", node)
    img = (
        f"<img src='{image_data_uri(str(path), path.stat().st_mtime)}'/>"
        if path
        else f"<div class='ao-emoji'>{ranks_by_id[node.rank].emoji}</div>"
    )
    key = office.agent_key(info.id, node.id)
    classes = ["ao-node"]
    if key == focus:
        classes.append("ao-focus")
    if active_ids is not None and node.id not in active_ids:
        classes.append("ao-dim")  # 이번 질문에 참여하지 않는 칸은 흐리게
    if state == "working":
        classes.append("ao-st-working")
    chain = info.chains[node.id]
    candidates = llm_factory.available_candidates(chain, models, info.id)
    model = candidates[0][0].model if candidates else "모델 없음"
    off = info.off(node.id)
    primary = chain.primary
    resting = llm_factory.skip_reason(primary, info.id)
    if off:  # 고른 모델이 꺼져 있으면 대안 모델을 슬쩍 보여 주지 않고 그대로 알린다
        model = f"⛔ {off[0]} 꺼짐" + (f" → {candidates[0][0].model}" if candidates else " · 실패 예정")
    elif resting and candidates and candidates[0][0] != primary:  # 거부·한도로 잠시 건너뛰는 중
        model = f"⚠️ {primary.model} 건너뜀({resting}) → {candidates[0][0].model}"
    elif info.plans[node.id].recommended and not info.plans[node.id].chosen_on_chain:  # 고르지 않음 → ⭐ 추천 기본
        model = f"⭐ {model}"
    badge = (
        f"<div><span class='ao-badge ao-b-{state}'>{html.escape(label)}{DOTS if state == 'working' else ''}</span></div>"
        if state
        else ""
    )
    team_tag = f"<div class='ao-team'>{html.escape(info.team.name)}</div>" if node.id == info.org.id else ""
    return (
        f"<a class='ao-link' href='#' id='{NODE_LINK}{key}'>{team_tag}"
        f"<div class='{' '.join(classes)}' title='{html.escape(node.specialty)}'>{img}"
        f"<div class='ao-name'>{html.escape(info.name(node.id))}</div>"
        f"<div class='ao-meta'>{html.escape(model)} · 📚{lessons.get(node.id, 0)}</div>{badge}</div></a>"
    )


def tree_html(info: TeamInfo, node: OrgNode, *args) -> str:
    children = "".join(tree_html(info, c, *args) for c in node.children)
    return f"<li>{node_html(info, node, *args)}{f'<ul>{children}</ul>' if children else ''}</li>"


def head_html(focus: str) -> str:
    """👔 부서장 칸 — 부서 조직도 맨 위 (팀장들의 위)."""
    model, _ = building_ui.head_model(models, dept_store, dept.id, dept_heads.dept_private(dept, teams_by_id))
    busy = [t for t in dept.teams if (r := dept_run_of(t)[0]) and not r["done"]]
    badge = (f"<div><span class='ao-badge ao-b-wait'>👀 {len(busy)}팀 일하는 중</span></div>" if busy else "")
    return (f"<a class='ao-link' href='#' id='{NODE_LINK}{office.HEAD}'>"
            f"<div class='ao-node ao-head{' ao-focus' if focus == office.HEAD else ''}' title='{html.escape(dept_head.persona)}'>"
            f"<div class='ao-emoji'>👔</div><div class='ao-name'>{html.escape(dept_head.name)}</div>"
            f"<div class='ao-meta'>부서장 · 🧭 배정 · ⚖️ 비평 · {html.escape(model)}</div>{badge}</div></a>")


def chart_html(focus: str) -> str:
    """🗂 부서 조직도 — 👤 사용자 ⟷ 👔 부서장 → 팀장들 → 팀원. focus = '팀 id/팀원 id' 또는 office.HEAD."""
    trees = []
    for tid in dept.teams:
        info = dept_infos[tid]
        run, active = dept_run_of(tid)
        trees.append(tree_html(info, info.org, run["statuses"] if run else {}, focus, active, storage.lesson_counts(tid)))
    return (
        CHART_CSS
        + "<div class='ao-org'><div class='ao-user'><div class='ao-face'>👤</div><b>사용자</b></div>"
        + "<div class='ao-arrow'>⟷</div>"
        + f"<div class='ao-tree'><ul><li>{head_html(focus)}<ul>{''.join(trees)}</ul></li></ul></div></div>"
        + "<div class='ao-hint'>👆 칸을 누르면 그 에이전트가 한 일을 아래에서 볼 수 있습니다 (다른 팀 칸을 누르면 그 팀 업무로 바뀝니다)</div>"
    )


# ════════════════════════════════════════════════════════════════════
# 타임라인·자료 렌더링
# ════════════════════════════════════════════════════════════════════
def render_brief(brief: DesiredState | None) -> None:
    if brief is None:
        return
    with st.container(border=True):
        st.markdown(f"**🎯 업무 브리프 (최종 상태 정의)** — {brief.goal}")
        if brief.success_criteria:
            st.markdown("**완료 기준**\n" + "\n".join(f"- {c}" for c in brief.success_criteria))
        extra = []
        if brief.constraints:
            extra.append("제약: " + " · ".join(brief.constraints))
        if brief.output_format:
            extra.append("형식: " + brief.output_format)
        if brief.assumptions:
            extra.append("가정: " + " · ".join(brief.assumptions))
        for line in extra:
            st.caption(line)


def render_web(web: WebContext | None) -> None:
    if web is None:
        return
    title = f"🌐 웹 검색 자료 {len(web.results)}건" if web.results else "🌐 웹 검색 — 사용한 자료 없음"
    with st.expander(title, expanded=False):
        if web.queries:
            st.caption("검색어: " + " · ".join(web.queries))
        for i, r in enumerate(web.results, 1):
            st.markdown(f"**[{i}] [{r.title}]({r.url})**  \n{r.snippet[:300]}")
        for note in web.notes:
            st.caption(f"ℹ️ {note[:300]}")


def render_tools(results: list[ToolResult]) -> None:
    """데이터 툴 결과 (시장 데이터·여행 달력 등) — 에이전트들이 근거로 쓴 사실 자료."""
    for r in results:
        with st.expander(r.title, expanded=False):
            if r.content:
                st.markdown(r.content)
            for note in r.notes:
                st.caption(f"ℹ️ {note[:300]}")


def render_meta(step: AgentAnswer) -> None:
    tokens = (
        f" · 토큰 {step.input_tokens or 0:,} → {step.output_tokens or 0:,}"
        if step.input_tokens is not None or step.output_tokens is not None
        else ""
    )
    fallback = ""
    if step.is_fallback:  # 왜 대안 모델이 썼는지 한 줄로 (자세한 오류는 '검증 기록'의 '건너뛴 모델')
        first = step.errors[0] if step.errors else ""
        fallback = f" · ⚠️ 대안 모델 — {first.split(': ', 1)[0]}: {llm_factory.failure_reason(first)}" if first else " · ⚠️ 대안 모델"
    attempts = f" · 작성 {step.attempts}회" if step.attempts > 1 else ""
    st.caption(f"{step.model.label} · {step.elapsed_sec}초{tokens}{fallback}{attempts}")


def critic_badge(step: AgentAnswer) -> str:
    """'🛡️ 보안부 부서장 (gpt-5.4)' — 누가 어느 모델로 비평했는지 (예전 기록은 빈 문자열)."""
    if not step.critic_model:
        return step.critic_by
    return f"{step.critic_by or '비평가'} ({step.critic_model.model})"


def render_verification(step: AgentAnswer) -> None:
    """비평가·하네스·자가 교정 기록."""
    if not (step.critic or step.harness or step.verification_log or step.errors):
        return
    marks = []
    if step.critic:
        # 워크플로우와 같은 합격 기준 (점수 + 심각한 지적 여부)
        cfg = verification.critic_settings(verification_cfg, team.verification)
        ok = verification.critic_passed(step.critic, cfg["min_score"])
        noted = " · 지적 있음" if ok and (step.critic.logical_leaps or step.critic.rule_violations) else ""
        by = critic_badge(step)
        marks.append(f"⚖️ 비평 {step.critic.score}/5 {'통과' if ok else '불합격'}{noted}" + (f" · {by}" if by else ""))
    if step.harness:
        marks.append("🧪 하네스 " + ("통과" if all(h.passed for h in step.harness) else "실패"))
    with st.expander("검증 기록 · " + (" · ".join(marks) if marks else "상세")):
        if step.critic:
            if step.critic_model:
                st.caption(f"⚖️ 비평한 사람·모델: {step.critic_by or '비평가'} · {step.critic_model.label}")
            st.markdown(f"**비평가 분석**: {step.critic.analysis}")
            for x in [*step.critic.logical_leaps, *step.critic.rule_violations]:
                st.markdown(f"- {x}")
        for h in step.harness:
            st.markdown(f"- 🧪 `{h.validator}` {'✅' if h.passed else '❌'} {h.log}")
        for log in step.verification_log:
            st.markdown(f"- 🔁 {log}")
        for err in step.errors:
            st.text(f"건너뛴 모델: {err[:300]}")


def route_of(step: AgentAnswer, root_id: str) -> str:
    if step.kind == "plan":
        return ""
    if step.node_id == root_id:
        return " → 👤 사용자에게 보고"
    return f" → {name_of(parents[step.node_id])}에게 보고"


def render_step_body(step: AgentAnswer, expand_result: bool = False) -> None:
    """한 단계의 내용 (분배 / 초안 / 검토·통합)."""
    if step.kind == "plan" and step.delegation:
        st.caption(step.delegation.analysis)
        st.markdown(step.content)
    elif step.review:
        r = step.review
        verdict = "✅ 승인" if r.verdict == "approve" else ("🧩 통합" if step.kind == "integrate" else "✏️ 보완")
        st.markdown(f"{verdict} · 하위 결과 {r.score}/10점")
        st.caption(f"분석: {r.analysis}")
        if r.issues:
            st.markdown("\n".join(f"- {issue}" for issue in r.issues))
        if r.comment:
            st.markdown(f"> {r.comment}")
        if r.verdict == "revise" or step.kind == "integrate":
            with st.expander(f"{name_of(step.node_id)} 결과 보기", expanded=expand_result):
                st.markdown(step.content)
    else:
        st.markdown(step.content)
    render_meta(step)
    render_verification(step)


def render_step(step: AgentAnswer, root_id: str) -> None:
    """전체 진행 타임라인의 한 단계."""
    with st.chat_message("assistant", avatar=avatar_for_chat(step.node_id)):
        st.markdown(f"**{name_of(step.node_id)}** · {KIND_LABELS[step.kind]}{route_of(step, root_id)}")
        render_step_body(step)


def final_answer(run: dict) -> AgentAnswer | None:
    mine = [s for s in run["steps"] if s.node_id == run["root_id"] and s.kind != "plan"]
    return mine[-1] if mine else None


def assigned_task(run: dict, node_id: str) -> str | None:
    """이 에이전트가 위에서 받은 업무 지시 (supervisor 면 브리프의 목표)."""
    if node_id == run["root_id"]:
        return run["brief"].goal if run.get("brief") else None
    for s in run["steps"]:
        if s.delegation:
            for a in s.delegation.assignments:
                if a.child_id == node_id:
                    return a.subtask
    parent = parents.get(node_id)
    if parent and any(s.node_id == parent for s in run["steps"]):
        return f"{name_of(parent)}의 업무를 그대로 넘겨받음"
    return None


# ════════════════════════════════════════════════════════════════════
# 에이전트 패널 — 조직도에서 고른 에이전트가 한 일 + 이미지 바꾸기
# ════════════════════════════════════════════════════════════════════
FACE_NOTE = (
    "올린 그림은 🏢 부서 사무실 캐릭터의 얼굴로도 쓰입니다 (증명사진·캐릭터 그림 모두 됩니다). 얼굴을 자동으로 찾아 주지는 않으니, "
    "얼굴이 그림 한가운데에 크게 오도록 잘라서 올려 주세요. 그림은 이 PC 에만 저장되고 GitHub 에는 올라가지 않습니다."
)


def avatar_buttons(folder: str, stem: str, normal, working=None, reset_label: str = "↩ 기본 이미지로") -> None:
    """💾 저장 · ↩ 되돌리기 — 에이전트 이미지와 부서장 얼굴이 같이 쓴다 (folder = 팀 id 또는 HEAD_FOLDER)."""
    b1, b2 = st.columns(2)
    if b1.button("💾 저장", key=f"save_av_{folder}_{stem}", disabled=normal is None, width="stretch"):
        try:
            save_avatar(folder, stem, normal.getvalue(), working.getvalue() if working else None)
        except AvatarError as e:
            st.warning(str(e))
        else:
            st.rerun()
    if b2.button(reset_label, key=f"reset_av_{folder}_{stem}", disabled=not has_custom_avatar(folder, stem),
                 width="stretch"):
        reset_avatar(folder, stem)
        st.rerun()


def render_avatar_editor(node_id: str) -> None:
    with st.expander("🖼 이 에이전트 이미지 바꾸기"):
        st.caption(
            "png·jpg·webp, 5MB 이하. 올린 그림은 가운데를 정사각형으로 잘라 저장합니다. '작업 중' 그림을 따로 올리지 않으면 "
            "말풍선(…)을 붙여 자동으로 만듭니다. 저장 위치: "
            f"`teams/{team_id}/avatars/{node_id}.png`"
        )
        st.caption(FACE_NOTE)
        c1, c2 = st.columns(2)
        normal_now, working_now = avatar_path(node_id), avatar_path(node_id, working=True)
        if normal_now:
            c1.image(str(normal_now), width=72, caption="현재 · 평소")
        if working_now:
            c2.image(str(working_now), width=72, caption="현재 · 작업 중")
        exts = settings.get("avatar", {}).get("allowed_ext", ["png", "jpg", "jpeg", "webp"])
        normal = st.file_uploader("평소 이미지", type=exts, key=f"up_{team_id}_{node_id}")
        working = st.file_uploader("작업 중 이미지 (선택)", type=exts, key=f"upw_{team_id}_{node_id}")
        avatar_buttons(team_id, node_id, normal, working)


def render_route_tab(run: dict) -> None:
    """🗺 여행 지도 탭 — 일차 선택 · 움직이는 경로 지도 · 방문지 표 (core/route.py)."""
    if not run["done"]:
        st.caption("최종 계획서가 나오면 지도를 만듭니다.")
        return
    if run.get("post_busy"):
        st.info("🗺 지도 만드는 중… 방문지를 뽑고 OpenStreetMap 에서 좌표를 확인하고 있습니다 (약 30초~1분).")
        return
    route: RouteResult | None = run.get("route")
    if route is None:
        if run.get("route_error"):
            st.warning(f"지도를 만들지 못했습니다: {run['route_error'][:200]}")
        final = final_answer(run)
        if final and st.button("🗺 지도 만들기", key=f"mkmap_{run['run_id']}"):
            with st.spinner("지도 만드는 중…"):
                run["route"] = build_route(final.content, models, cache_path=DATA_DIR / "geocode_cache.json")
            st.rerun(scope="fragment")
        return

    days = sorted({s.day for s in route.itinerary.stops})
    day = st.radio("보기", [0, *days], format_func=lambda d: "전체 일정" if d == 0 else f"{d}일차",
                   horizontal=True, key=f"mapday_{run['run_id']}")
    st.caption("▶ 버튼을 누르면 시간 순서대로 이동 경로가 그려집니다 · 점선은 이동 방향으로 흐릅니다 · "
               "마커 숫자 = 일차-순서 · 마커를 누르면 메모가 보입니다")
    frame_ui.html_frame(map_html(route, day or None, run.get("trip_start")), height=540)
    rows = [
        {"일차": s.day, "순서": s.order, "시간": s.time, "종류": f"{CATEGORIES[s.category][0]} {CATEGORIES[s.category][1]}",
         "장소": s.name, "메모": s.note, "위치": "확인됨" if route.verified.get(f"{s.day}-{s.order}") else "추정"}
        for s in route.itinerary.stops if not day or s.day == day
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    if route.notes:
        with st.expander("지도 생성 참고"):
            for note in route.notes:
                st.text(note[:300])


def build_music(r: dict, answer: str) -> None:
    """최종 답변의 가사·Lyria 블록으로 곡을 만들어 r['music'] 에 둔다 (유료). 편집 버전 기록(v1 = 원본)도 여기서 시작한다.

    백그라운드 스레드(on_finish)와 화면 버튼 양쪽에서 부른다. 다시 만들면 gen2, gen3 … 폴더에 따로 둔다.
    """
    opts = r.get("harness_options") or {}
    previous = r.get("music") or {}
    gen = previous.get("gen", 0) + 1
    brief = r.get("brief")
    brief_text = r["question"] + (f"\n목표: {brief.goal}" if brief else "")
    track = music.make_track(
        answer, DATA_DIR / "music" / r["run_id"] / f"gen{gen}", MUSIC_CFG, kind=opts.get("music_kind"),
        length=opts.get("music_length"), brief=brief_text,
    )
    r["music"] = {"track": track, "history": audio_edit.start_history(track.best.path), "gen": gen,
                  "cost": round(previous.get("cost", 0.0) + track.cost_usd, 2), "last_edit": None}
    r.pop("music_error", None)


def start_music(run: dict, answer: str) -> None:
    """버튼으로 곡 만들기·다시 만들기 — 백그라운드 스레드에서 (여행 지도와 같은 방식).

    화면 스크립트 안에서 기다리면 그동안 화면이 멈추고 새로 고침하면 끊긴다.
    post_busy 동안 화면이 1초마다 갱신되다가 끝나면 watch_run_state 가 전체를 다시 그려 플레이어를 보여 준다.
    """
    run["post_busy"] = True
    run["music_started"] = time.time()
    run.pop("music_error", None)
    label = "🎵 곡 만드는 중 (Lyria)"
    run["activity"].setdefault(run["root_id"], label)  # 💬 추가 질문에 답하는 중이면 그 표시를 덮지 않는다

    def work() -> None:
        try:
            with usage.scope(team_id=run.get("team_id", ""), run_id=run["run_id"]):
                build_music(run, answer)
        except Exception as e:  # noqa: BLE001 — 실패해도 결과·결정은 막지 않는다
            run["music_error"] = f"{type(e).__name__}: {e}"
        finally:
            end_activity(run, label)  # 그 사이 💬 추가 질문이 단 '답하는 중'은 남긴다
            run["post_busy"] = False

    threading.Thread(target=work, name=f"music-{run['run_id'][:8]}", daemon=True).start()


def recover_music(run: dict, answer: str) -> dict | None:
    """서버를 다시 켜 되살린 업무: 이미 만든 곡 파일이 있으면 다시 생성(유료)하지 않고 불러온다."""
    folders = sorted((DATA_DIR / "music" / run["run_id"]).glob("gen*"), key=lambda p: int(p.name[3:] or 0))
    opts = run.get("harness_options") or {}
    track = music.recover_track(folders[-1], answer, MUSIC_CFG, opts.get("music_kind"), opts.get("music_length")) if folders else None
    if track is None:
        return None
    run["music"] = {"track": track, "history": audio_edit.start_history(track.best.path), "gen": len(folders),
                    "cost": track.cost_usd, "last_edit": None}
    return run["music"]


def music_report(run: dict) -> str:
    """채택 파일(.md)에 붙일 음원 정보 — 모델·길이·비용·편집 기록·Lyria 입력."""
    state = run["music"]
    track: music.MusicTrack = state["track"]
    history: audio_edit.History = state["history"]
    now = history.now
    lines = [
        f"- 모델: {track.model} · {'반주' if track.kind == music.INSTRUMENTAL else '노래(보컬)'}"
        + (f" · 요청 길이 {music.fmt_time(track.length_sec)}" if track.length_sec else ""),
        f"- 저장한 버전: {now.label} · 길이 {music.fmt_time(now.duration)}" + (f" · {now.lufs:.1f} LUFS" if now.lufs is not None else ""),
        f"- 예상 비용(누적): 약 ${state['cost']:.2f} · 생성 {len(track.takes)}회" + (f" (다시 만들기 포함 {state['gen']}차)" if state["gen"] > 1 else ""),
    ]
    if track.best.grade:
        lines.append(f"- Gemini 채점: {track.best.grade.score}/5 — {track.best.grade.heard[:200]}")
    edits = [v for v in history.versions[1: history.current + 1]]
    if edits:
        lines += ["", "편집 기록 (CPU 후처리):"] + [f"- {v.label}: {v.note}" for v in edits]
    lines += ["", "Lyria 입력:", "", "```text", track.lyria_input, "```"]
    return "\n".join(lines)


def render_music_section(run: dict) -> None:
    """🎵 음원 — 듣기·받기·예상 비용·채점, 다시 만들기, ✂️ 편집(버전 기록·되돌리기·전후 비교)."""
    rid = run["run_id"]
    st.markdown("#### 🎵 음원 (Gemini Lyria)")
    if run.get("post_busy"):
        waited = int(time.time() - run.get("music_started", time.time()))
        st.info(f"🎵 Lyria 로 곡 만드는 중… ({waited}초째, 보통 30초~2분 · 최대 {music.LYRIA_TIMEOUT_SEC // 60}분이면 오류로 끝납니다). "
                "새로 고침하거나 다른 팀을 봐도 계속 만들고, 끝나면 여기에 플레이어가 나옵니다.")
        return
    final = final_answer(run)
    blocks = music.extract_blocks(final.content) if final else music.MusicBlocks("", "")
    opts = run.get("harness_options") or {}
    model = music.pick_model(music.parse_length(opts.get("music_length")), MUSIC_CFG)
    price = music.estimate_cost(model, MUSIC_CFG)
    state = run.get("music")
    if state is None and final and blocks.prompt:
        state = recover_music(run, final.content)

    if state is None:
        if run.get("music_error"):
            st.warning(f"곡을 만들지 못했습니다: {run['music_error'][:300]}")
        if not blocks.prompt:
            st.caption("최종 답변에 ```lyria 블록이 없어 곡을 만들 수 없습니다.")
            return
        if st.button(f"🎵 곡 만들기 ({model} · 유료 약 ${price:.2f})", key=f"mkmusic_{rid}", type="primary"):
            start_music(run, final.content)
            st.rerun()
        return

    track: music.MusicTrack = state["track"]
    history: audio_edit.History = state["history"]
    now = history.now
    st.audio(now.path.read_bytes(), format="audio/mpeg")
    grade = track.best.grade
    st.caption(
        f"{now.label} · {music.fmt_time(now.duration)}"
        + (f" (요청 {music.fmt_time(track.length_sec)})" if track.length_sec else "")
        + (f" · {now.lufs:.1f} LUFS" if now.lufs is not None else "")
        + f" · {track.model} · 예상 비용 누적 약 ${state['cost']:.2f} (생성 {len(track.takes)}회)"
        + (f" · Gemini 채점 {grade.score}/5" if grade else "")
        + " · SynthID 워터마크 포함"
    )
    c1, c2 = st.columns(2)
    c1.download_button("⬇ MP3 받기", data=now.path.read_bytes(), file_name=f"{team_id}_{rid[:8]}_{now.label}.mp3",
                       mime="audio/mpeg", key=f"dl_mp3_{rid}_{now.label}", width="stretch")
    if c2.button(f"🔁 Lyria 로 다시 만들기 (유료 약 ${price:.2f}, 편집 기록은 새로 시작)", key=f"regen_{rid}",
                 width="stretch"):
        start_music(run, final.content if final else "")
        st.rerun()
    if run.get("music_error"):  # 다시 만들기가 실패하면 이전 곡은 그대로 두고 이유만 보여 준다
        st.warning(f"다시 만들지 못했습니다 (이전 곡 유지): {run['music_error'][:300]}")
    for note in track.notes:
        st.caption(f"ℹ️ {note}")
    with st.expander("Lyria 에 보낸 입력 · 생성·채점 기록"):
        st.code(track.lyria_input, language="text")
        for i, take in enumerate(track.takes):
            mark = " ← 사용" if i == track.chosen else ""
            g = take.grade
            st.markdown(f"**{i + 1}번째 생성**{mark} · {music.fmt_time(take.duration)}"
                        + (f" · 채점 {g.score}/5 — {g.heard[:200]}" + (f" / 문제: {'; '.join(g.issues)}" if g.issues else "") if g else ""))

    # ── ✂️ 편집: 요청 → 편집 계획(JSON) → CPU 처리 → 길이·라우드니스 재측정 → 새 버전 ──
    st.markdown("##### ✂️ 편집 (CPU 후처리 — 추가 비용 없음)")
    st.caption("예: 30초로 줄여 · 키 한 음 낮춰 · 템포 10% 빠르게 · 끝에 페이드아웃 · 리버브 조금 · 음량 맞춰. "
               "가사·멜로디·장르 변경은 후처리로 안 되고 다시 생성해야 합니다.")
    with st.form(f"edit_form_{rid}", clear_on_submit=True):
        request = st.text_input("편집 요청", placeholder="예: 끝에 3초 페이드아웃하고 음량 맞춰")
        submitted = st.form_submit_button("✂️ 편집 적용", type="primary")
    if submitted and request.strip():
        with st.spinner("편집 계획을 세우고 오디오를 처리하는 중… (템포·키 변경은 30초 이상 걸릴 수 있음)"):
            try:
                plan, result = audio_edit.plan_and_apply(history, request, models, now.path.parent,
                                                         high_quality=bool(MUSIC_CFG.get("edit_high_quality")))
            except Exception as e:  # noqa: BLE001 — 모델 없음·디코딩 실패 등
                plan, result = None, audio_edit.EditResult(None, [], [f"{type(e).__name__}: {str(e)[:300]}"])
        state["last_edit"] = {"request": request.strip(), "plan": plan, "result": result}
        st.rerun()

    last = state.get("last_edit")
    if last:
        result: audio_edit.EditResult = last["result"]
        if result.version:
            st.success(f"'{last['request']}' → {result.version.label} 만듦 · " + " · ".join(result.checks))
        for problem in result.problems:
            (st.warning if result.version else st.error)(problem)
        if last["plan"] is not None:
            with st.expander("편집 계획 (JSON)"):
                st.json(last["plan"].model_dump())

    u1, u2, u3 = st.columns(3)
    if u1.button("↩ 되돌리기", key=f"undo_{rid}", disabled=history.current <= 0, width="stretch"):
        history.undo()
        state["last_edit"] = None
        st.rerun()
    if u2.button("↪ 다시 하기", key=f"redo_{rid}", disabled=history.current >= len(history.versions) - 1, width="stretch"):
        history.redo()
        state["last_edit"] = None
        st.rerun()
    u3.caption("버전: " + " → ".join(f"**{v.label}**" if i == history.current else v.label for i, v in enumerate(history.versions)))
    if history.previous:
        b1, b2 = st.columns(2)
        b1.caption(f"이전 {history.previous.label} · {music.fmt_time(history.previous.duration)} — {history.previous.note[:40]}")
        b1.audio(history.previous.path.read_bytes(), format="audio/mpeg")
        b2.caption(f"지금 {now.label} · {music.fmt_time(now.duration)} — {now.note[:40]}")
        b2.audio(now.path.read_bytes(), format="audio/mpeg")


def render_agent_panel(node_id: str, run: dict | None) -> None:
    node = nodes[node_id]
    rank = ranks_by_id[node.rank]
    with st.container(border=True):
        c_img, c_info = st.columns([1, 6])
        working = bool(run and node_id in run["activity"])
        path = avatar_path(node_id, working=working)
        if path:
            c_img.image(str(path), width=72)
        else:
            c_img.markdown(f"<div style='font-size:48px'>{rank.emoji}</div>", unsafe_allow_html=True)
        cands = llm_factory.available_candidates(member_chains[node_id], models)
        model = cands[0][0].label + (" (대안)" if cands and cands[0][1] else "") if cands else "모델 없음"
        off = chosen_off(node_id)
        if off:
            model = f"⛔ 고른 모델 꺼짐: {off[0]} ({off[1]})" + (
                f" → 대안 {cands[0][0].label}" if cands else " → 맡기면 이 팀원은 실패합니다 (유료 모델로 넘어가지 않음)")
        state = run["statuses"].get(node_id) if run else None
        c_info.markdown(f"#### {name_of(node_id)}" + (f" · {state[1]}" if state else ""))
        c_info.caption(f"{rank.name} · {node.specialty or rank.role} · {model} · 📚 교훈 {storage.lesson_counts(team_id).get(node_id, 0)}개")

        if run:
            task_text = assigned_task(run, node_id)
            if task_text:
                st.markdown(f"**📥 맡은 업무** — {task_text}")
            if node_id in run["activity"]:
                st.markdown(f"<span class='ao-badge ao-b-working'>{html.escape(run['activity'][node_id])}{DOTS}</span>",
                            unsafe_allow_html=True)
            my_steps = [s for s in run["steps"] if s.node_id == node_id]
            drafting = run["drafting"].get(node_id)  # 이 에이전트가 지금 쓰고 있는 초안 (형제들도 동시에 씀)
            if my_steps or drafting:
                # 자세한 내용은 고정 높이 상자 안에서 스크롤
                with st.container(height=380):
                    for s in my_steps:
                        st.markdown(f"**{KIND_LABELS[s.kind]}**{route_of(s, run['root_id'])}")
                        render_step_body(s, expand_result=True)
                        st.divider()
                    if drafting:
                        st.markdown("**✍️ 지금 작성 중인 초안**")
                        st.markdown(drafting + "▌")
            elif node_id not in run_members(org, run["root_id"], run):
                st.caption(f"⚡ 빠른 답 — 이번 업무는 {name_of(run['root_id'])}이(가) 혼자 답합니다." if run.get("quick")
                           else "이번 업무의 문의 대상 아래에 있지 않은 에이전트입니다.")
            elif not run["done"]:
                st.caption("아직 차례가 오지 않았습니다.")
            else:
                st.caption("이번 업무에서는 일을 맡지 않았습니다 (supervisor 가 필요한 전문가만 골라 맡김).")
        render_avatar_editor(node_id)


# ════════════════════════════════════════════════════════════════════
# 사람의 최종 결정
# ════════════════════════════════════════════════════════════════════
def adoptable_steps(run: dict) -> list[AgentAnswer]:
    """채택 후보 = 에이전트별 마지막 결과 (분배 단계 제외). 최종 결과(supervisor)를 맨 앞에."""
    last = {s.node_id: s for s in run["steps"] if s.kind != "plan"}
    final = final_answer(run)
    others = [s for nid, s in last.items() if not final or nid != final.node_id]
    return ([final] if final else []) + others


def revisions(run: dict) -> list[tuple[followup.FollowupTurn, AgentAnswer]]:
    """결정 전 수정 요청으로 만든 수정본들 (v1, v2 … 순서). 채택 후보와 같은 AgentAnswer 모양으로 바꿔 둔다."""
    final = final_answer(run)
    out = []
    for t in run.get("followups") or []:
        if t.revised and final:
            out.append((t, AgentAnswer(
                node_id=final.node_id, rank_id=final.rank_id, kind=final.kind, content=t.content,
                model=t.model or final.model, harness=t.harness, verification_log=t.log, elapsed_sec=t.elapsed_sec,
                critic=t.critic, critic_model=t.critic_model, critic_by=t.critic_by,  # 👔 부서장 검토 — 채택하면 기록에 남는다
            )))
    return out


def current_result(run: dict) -> tuple[AgentAnswer | None, str]:
    """지금 화면에 보여 줄 최종 결과 = 가장 최근 수정본, 없으면 워크플로우의 최종 결과. (결과, 표시 이름)"""
    revs = revisions(run)
    if revs:
        turn, answer = revs[-1]
        return answer, f"✏️ 수정본 v{turn.version}"
    return final_answer(run), ""


def decision_candidates(run: dict) -> list[tuple[str, AgentAnswer]]:
    """(라벨, 안) — 수정본(최신 먼저) → 원래 최종 → 다른 에이전트 결과."""
    revs = revisions(run)
    items = [(f"✏️ 수정본 v{t.version}" + (" (최신)" if i == 0 else ""), a) for i, (t, a) in enumerate(reversed(revs))]
    for i, step in enumerate(adoptable_steps(run)):
        tail = (" (원래 최종)" if revs else " (최종)") if i == 0 else ""
        items.append((f"{name_of(step.node_id)} {KIND_LABELS[step.kind]}{tail}", step))
    return items


def followup_evidence(run: dict) -> str:
    """후속 대화에 넘길 근거 자료 (데이터 툴 · 📎 첨부 파일 + 웹 검색) — 비평가와 같은 글자 예산."""
    if run.get("restored") and not run.get("evidence_restored"):
        # 앱을 다시 켜서 되살린 업무는 근거 자료가 비어 있다 (실행 기록에 저장하지 않음) → 체크포인트에서 한 번 되찾는다
        run["evidence_restored"] = True
        run["tools"], run["web"] = saved_evidence(make_graph(), org, run["run_id"])
    parts = [f"## {t.title}\n{t.content}" for t in run.get("tools") or [] if t.content]
    web = run.get("web")
    if web and web.results:
        parts.append("## 🌐 웹 검색 결과\n" + web.as_prompt())
    budget = verification.critic_settings(verification_cfg, team.verification).get("evidence_chars", 6000)
    evidence = verification.trim_evidence(parts, budget)
    original = concept_ui.followup_original(run) if is_concept else ""  # 개념 수정: 원본 전문 (변경 제안의 find 를 복사할 글 — 줄이지 않는다)
    return "\n\n".join(x for x in (original, evidence) if x)


def render_diff(t: followup.FollowupTurn, fold: bool = True) -> None:
    """🔍 코드가 앞 버전과 견준 바뀐 곳 — 바뀐 줄만 전·후로 (바뀌지 않은 부분은 보이지 않음). 요청하지 않은 곳일 수 있으면 경고.
    fold=False: 이미 접힌 칸 안(🕘 지난 업무)이라 펼친 채로 — Streamlit 은 접는 칸 안에 접는 칸을 둘 수 없다."""
    summary = followup.diff_summary(t)
    if not summary or not t.diff:
        if summary:
            st.caption(summary)
        return
    odd = any(b.unrequested for b in t.diff)
    body = st.expander(summary, expanded=odd) if fold else st.container()
    with body:
        if not fold:
            st.markdown(f"**{summary}**")
        for b in t.diff:
            where = b.where or "(글 맨 앞)"
            if b.unrequested:
                st.warning(f"⚠️ {where} — 요청·바뀐 점 설명에 이곳을 가리키는 말이 없습니다 (코드 추정). 요청하지 않은 변경인지 확인하세요.")
            else:
                st.caption(where)
            before, after = st.columns(2)
            before.code(b.before or "(없음 — 새로 넣은 곳)", language=None, wrap_lines=True)
            after.code(b.after or "(지움)", language=None, wrap_lines=True)


def render_turn(t: followup.FollowupTurn, head_name: str, avatar: str | None = None, fold: bool = True):
    """수정 대화 한 번 — 요청 · 답 · 수정본 vN · 🔍 바뀐 곳 · 모델·기록 · 👔 부서장 검토. 답 상자를 돌려준다 (버튼을 더 넣을 수 있게).
    결정 전 화면(render_followup)과 🕘 지난 업무 창(fold=False — 접힌 칸 안)이 함께 쓴다."""
    with st.chat_message("user"):
        st.markdown(t.request)
    box = st.chat_message("assistant", avatar=avatar)
    with box:
        st.markdown(t.reply or "(답변 없음)")
        if t.revised:
            checks = ""
            if t.harness:
                checks = " · 🧪 형식 검사 " + ("통과" if all(h.passed for h in t.harness) else "실패 — 채택 전에 확인")
            st.markdown(f"**✏️ 수정본 v{t.version}**{checks}" + "".join(f"\n- {c}" for c in t.changes))
            render_diff(t, fold)
        meta = f"{t.model.label} · {t.elapsed_sec}초" if t.model else ""
        st.caption(meta + "".join(f" · {x}" for x in t.log))
        if t.critic or t.auto_fixed or t.auto_fixed_earlier:  # 👔 부서장 검토 — 누가·어느 모델로, 점수·합격 여부, 지적, 부서장이 직접 고친 점, 남은 추가로 고칠 점
            st.markdown(followup.head_review_markdown(t, critic_badge(t) or head_name))
    return box


def render_followup(run: dict) -> None:
    """💬 결정 전에 결과에 대해 묻거나 고쳐 달라고 한다 — 최종 답변자(supervisor)가 답하거나 수정본을 만든다."""
    root = run["root_id"]
    turns: list[followup.FollowupTurn] = run.setdefault("followups", [])
    st.markdown("#### 💬 결과에 대해 묻기 · 수정 요청")
    critic_cfg = verification.critic_settings(verification_cfg, team.verification)  # 비평을 껐거나 상한 0 인 팀은 안내가 다르다
    st.caption(f"궁금한 점을 묻거나 고칠 점을 말하면 **{name_of(root)}**이(가) 답하거나 수정본을 만듭니다. "
               "질문인지 수정인지는 에이전트가 판단하고('❓ 질문만'·'✏️ 고쳐 줘' 버튼으로 직접 정해 보낼 수도 있습니다), "
               "수정본은 아래 '채택할 안'에 추가됩니다. " + followup.review_note(dept_head.name, critic_cfg))
    pending = run.get("followup_pending")
    newest = next((t for t in reversed(turns) if t.revised), None)  # 지금 결과인 수정본 — 여기에만 '다음 수정 요청' 버튼
    send_fixes = ""
    for t in turns:
        box = render_turn(t, dept_head.name, avatar_for_chat(root))
        if t is newest and not pending and t.repeated and not t.waived and box.button(
                "🙆 이 지적은 괜찮음", key=f"waive_{run['run_id']}_{t.version}",
                help="부서장이 되풀이한 지적을 이 수정본에서만 넘깁니다. 넘긴 지적은 검증 기록에 남고, 다음 수정 요청에는 넣지 않습니다."):
            followup.waive(t)
            storage.save_followups(run["run_id"], followup.dump_turns(turns))
            st.rerun()
        fixes = followup.next_request(t) if t is newest and not pending else ""  # 부서장이 직접 고친 뒤에도 남은 것만 — 최신 수정본에만
        if fixes and box.button(f"🛠 {dept_head.name}이(가) 짚은 점을 고쳐 달라고 요청",
                                key=f"send_fixes_{run['run_id']}_{t.version}",
                                help=f"{dept_head.name}이(가) 직접 고친 뒤에도 남은 지적과 '추가로 고칠 점'을 그대로 "
                                     "다음 수정 요청으로 보냅니다. 누르지 않으면 더 고치지 않습니다."):
            send_fixes = fixes
    if send_fixes:
        start_background_followup(run, send_fixes, "revise")
        st.rerun()
    if pending:  # 💬 백그라운드에서 답하는 중 — 사무실·⏱ 호출 모니터가 계속 움직인다 (바꾸기·중단도 거기서)
        with st.chat_message("user"):
            st.markdown(pending["request"])
        with st.chat_message("assistant", avatar=avatar_for_chat(root, working=True)):
            st.markdown(f"**{name_of(root)}** · 💬 추가 질문 답하는 중…")
            st.caption("위 진행 막대와 **⏱ 호출 모니터**에서 진행을 보고, 느리면 다른 모델로 바꾸거나 중단할 수 있습니다. "
                       + followup.review_note(dept_head.name, critic_cfg, waiting=True) + "이 화면이 저절로 바뀝니다.")
        return
    if run.get("followup_error"):
        st.warning(run["followup_error"])
    with st.form(f"followup_{run['run_id']}", clear_on_submit=True):
        text = st.text_area("요청", height=80, label_visibility="collapsed",
                            placeholder="예: 3번 근거가 뭐야? / 정의를 두 문장으로 줄여줘 / 비교 표에 항목 하나 추가해줘")
        # 고르는 칸(라디오) 대신 보내기 버튼 셋 — 누르는 횟수가 같고, 라디오는 채택 뒤 폼이 사라질 때 AppTest 가 지난 화면의 값을 찾다 멈췄다
        pressed = [mode for mode, col in zip(followup.MODES, st.columns(len(followup.MODES)))
                   if col.form_submit_button(followup.MODES[mode], help=MODE_HELP[mode])]
    mode = pressed[0] if pressed else "auto"
    request = text.strip() if pressed else ""
    mode_key = f"followup_mode_{run['run_id']}"  # 주소 확인 단계(커리어)를 거쳐 나중에 보내도 고른 것을 쓴다
    if request:
        st.session_state[mode_key] = mode
    if is_career:  # 글에 적은 GitHub·웹 주소 → 확인 뒤 가져와 이 업무의 근거 자료에 더한다 (career_ui.followup_step)
        request = career_ui.followup_step(run, request, lambda: followup_evidence(run))
    if not request:
        return
    start_background_followup(run, request, st.session_state.pop(mode_key, "auto"))
    st.rerun()


MODE_HELP = {"auto": "질문인지 수정인지 에이전트가 판단합니다.",
             "question": "결과를 고치지 않고 답만 합니다 — 수정본·형식 검사·부서장 검토가 없어 빠릅니다.",
             "revise": "수정 요청으로 보고 수정본을 만듭니다 (부서장이 검토합니다)."}


def start_background_followup(run: dict, request: str, mode: str = "auto") -> None:
    """💬 추가 질문·수정 요청을 본 업무처럼 백그라운드 스레드로 (core/live.start_followup). 값은 지금 미리 잡아 둔다."""
    root = run["root_id"]
    node = nodes[root]
    agent = OrgAgent(node, ranks_by_id[node.rank], team, models, names={n: name_of(n) for n in nodes},
                     skills=load_skills(team_id), chain=member_chains[root])
    current, _ = current_result(run)
    turns = list(run.get("followups") or [])
    validators = list(dict.fromkeys([*team.harness.validators, *(run.get("extra_validators") or [])]))
    evidence = followup_evidence(run)
    pick = team_lessons(storage, team_id, lesson_budget(settings), run["question"]).get(root)  # 실행과 같은 교훈 고르기 (글자 한도·질문 관련도)
    lessons = pick.texts if pick else None
    options = {**team.harness.options, **check_options(run)}
    brief = run.get("brief")
    head = followup.HeadReview(  # 👔 수정본은 부서장이 마지막으로 검토 — 본 업무의 비평과 같은 모델·설정·검토 기준
        plan=dept_heads.critic_plan(models, team, member_chains, org.id, dept_head, dept_store.get(dept.id)),
        cfg=verification.critic_settings(verification_cfg, team.verification),
        criteria=[*team.review_criteria, *(brief.success_criteria if brief else [])])

    def work():
        return followup.respond(agent, run["question"], current.content, request, turns, evidence, lessons,
                                validators, options, team.harness.max_retries, head, mode)

    def on_finish(r: dict) -> None:
        # 대화를 실행 기록에 남긴다 — 앱을 다시 켜도 수정본(채택 후보)·부서장 검토가 보이고, 채택한 뒤에도 🕘 지난 업무에서 다시 본다
        storage.save_followups(r["run_id"], followup.dump_turns(r.get("followups") or []))
        storage.set_status(r["run_id"], "awaiting_human")
        save_monitor(r)  # 💬 문의 호출까지 포함한 ⏱ 호출 기록

    storage.set_status(run["run_id"], FOLLOWUP_RUNNING)
    start_followup(run, request, work, on_finish=on_finish, agent_id=root)


def check_options(run: dict) -> dict:
    """검산 옵션 = 데이터 툴이 계산한 값(현재가·보유 수량 등) + 업무 양식 옵션(stock_checks 등)."""
    options: dict = {}
    for tool in run.get("tools") or []:
        options.update(tool.harness_options)
    return {**options, **(run.get("harness_options") or {})}


def calc_report(run: dict, answer: str) -> str:
    """주식 업무의 코드 검산표 (점수·평균가·손익비·평단). 검산 대상이 없으면 빈 문자열."""
    options = check_options(run)
    return stock_calc.report(answer, options) if options.get("stock_checks") else ""


def save_adopted(run: dict, decision: HumanDecision) -> list[str]:
    """채택한 결과를 results/<팀>/ 에 파일로 저장 (여행 팀은 지도 .html, 설계 팀은 도면·3D 도). 실패해도 결정은 유지된다."""
    try:
        html_text = None
        if ROUTE_MAP in team.features:
            route = run.get("route")
            # 사람이 고쳤거나 최종안이 아닌 다른 안을 채택했으면, 채택한 내용으로 지도를 다시 만든다
            if decision.edited or decision.adopted_node_id != run["root_id"] or route is None:
                with st.spinner("채택한 계획으로 지도를 다시 만드는 중…"):
                    route = build_route(decision.final_answer, models, cache_path=DATA_DIR / "geocode_cache.json")
                run["route"] = route
            html_text = map_html(route, trip_start=run.get("trip_start")) if route else None
        names = {nid: name_of(nid) for nid in nodes}
        appendix = calc_report(run, decision.final_answer)  # 채택한(수정한) 내용 기준으로 다시 검산
        audio_path, title = None, "코드 검산 (점수·평균가·손익비)"
        if not appendix:  # 인프라 보안 팀: 채택한(수정한) 답변의 diff 로 다시 재검사한 표
            appendix = iac_patch.verification_report(decision.final_answer, check_options(run))
            title = "수정안 재검사 (코드)" if appendix else title
        if MUSIC_TRACK in team.features and run.get("music"):
            # 음악 팀: 지금 고른 버전(편집본)의 MP3 를 .md 옆에 저장 — 곡은 다시 만들지 않는다 (유료·매번 다름)
            audio_path, appendix, title = run["music"]["history"].now.path, music_report(run), "음원 (Gemini Lyria)"
        extra = design_ui.adopted_files(run, decision) if is_design else None  # 레이아웃 JSON·DXF·PNG·3D
        if is_career:  # 자소서·포트폴리오 문서 (.md · .docx · .hwpx) — 채택한(고친) 내용으로 다시 만든다
            try:
                extra = career_ui.adopted_files(run, decision)
            except Exception as e:  # noqa: BLE001 — 문서 만들기가 실패해도 채택 기록(.md)은 저장한다
                extra = None
                run["save_error"] = f"Word·한글 문서를 만들지 못해 기록(.md)만 저장했습니다: {type(e).__name__}: {e}"
                run["notes"].append(f"결과 파일 저장 일부 실패: {run['save_error']}")
        if is_edu:  # 선생님 만들기 → 과목 저장 · 질문 → 질문 기록 (data/learning/)
            education_ui.on_adopt(edu_ctx, run, decision)
        if is_voice:  # 맞춤 Colab 묶음(노트북·안내·원본 스크립트 — 녹음은 넣지 않음) → 지난 업무 창에서 다시 받기
            extra = voice_ui.adopted_files(run)
        paths = export_adopted(run, decision, team_id, team.name, names, RESULTS_DIR, team.disclaimer, html_text, appendix,
                               audio_path=audio_path, appendix_title=title, extra_files=extra)
        return [str(p) for p in paths]
    except Exception as e:  # noqa: BLE001
        run["save_error"] = f"결과 파일을 저장하지 못했습니다: {type(e).__name__}: {e}"
        run["notes"].append(f"결과 파일 저장 실패: {type(e).__name__}: {e}")
        return []


def submit_decision(run: dict, decision: HumanDecision) -> None:
    """멈춰 있던 그래프를 사람의 결정으로 재개하고, 생성된 교훈을 기록한다."""
    lessons, merged, cleanup, notes = [], [], [], []
    with st.spinner("결정을 반영하고 에이전트별 피드백을 정리하는 중…"),             usage.scope(team_id=team_id, run_id=run["run_id"], purpose="결정 반영·교훈"):
        for kind, payload in resume_with_decision(make_graph(), org, decision, run["run_id"]):
            if kind == "lessons":
                lessons = payload
            elif kind == "merged":
                merged = payload
            elif kind == "cleanup":
                cleanup = payload
            elif kind == "note":
                notes.append(payload)
    storage.save_decision(run["run_id"], decision)  # 피드백이 있는 결과만 저장소에 남는다
    save_monitor(run)  # 교훈 생성 호출까지 포함한 ⏱ 호출 기록
    if decision.action == "adopt":
        run["saved_files"] = save_adopted(run, decision)
    run.update(status="adopted" if decision.action == "adopt" else "rejected",
               decision=decision, lessons=lessons, merged=merged, cleanup=cleanup, notes=run["notes"] + notes)
    delete_thread(run["run_id"])  # 결정·교훈까지 runs.db 에 저장했으므로 더 이상 쓰지 않는 중간 체크포인트를 비운다


def render_final_and_decision(run: dict, run_key: tuple) -> None:
    final, version = current_result(run)  # 결정 전에 수정을 요청했으면 가장 최근 수정본
    if final and run["status"] in DECIDED:
        final, version = final_answer(run), ""
        decision = run.get("decision")
        if decision and decision.action == "adopt" and decision.final_answer.strip():
            # 채택한 뒤에는 채택한 내용(수정본·직접 고친 글)을 보여 준다 — 원래 결과로 되돌리면 '수정이 반영 안 됨'으로 보인다
            final = final.model_copy(update={"node_id": decision.adopted_node_id or final.node_id,
                                             "content": decision.final_answer})
            version = "✅ 채택한 안"
    if final:
        st.markdown(f"#### 📌 최종 결과 — {name_of(final.node_id)}" + (f" · {version}" if version else ""))
        if is_concept:
            entry, category = concept_ui.result_tabs(final.content, run)  # 최종본·검증 로그·GitHub 요약·적용 계획
            concept_ui.listen_panel(entry, run, RESULTS_DIR / team_id, models, save_monitor, category)  # 🎧 results/<팀>/<범주>/
        else:
            with st.container(height=420, border=True):
                st.markdown(education_ui.result_text(run, final.content) if is_edu else final.content)  # 퀴즈 정답은 감춤
            st.download_button("⬇ 최종 결과 받기 (.md)", data=final.content, file_name=f"{team_id}_{run['run_id'][:8]}.md",
                               mime="text/markdown", key=f"dl_final_{run['run_id']}")
        if MUSIC_TRACK in team.features:
            render_music_section(run)
        report = calc_report(run, final.content)
        if report:
            # LLM 이 쓴 숫자를 코드로 다시 계산한 결과 — 판단 전에 꼭 확인할 값
            with st.expander("🧮 코드 검산 — 점수·평균 매수가·손익비·평단 (LLM 이 아닌 코드 계산)", expanded=True):
                st.markdown(report)
        iac_report = iac_patch.verification_report(final.content, check_options(run))
        if iac_report:
            # 인프라 보안 팀: LLM 이 쓴 diff 를 원본 사본에 적용해 코드가 다시 검사한 결과 — 채택 전에 꼭 확인할 값
            with st.expander("🔁 수정안 재검사 — diff 를 원본 사본에 적용해 다시 검사 (LLM 이 아닌 코드)", expanded=True):
                st.markdown(iac_report)
        if is_design:
            design_ui.preview(run, final.content)  # 📐 층별 평면도·검증·3D 뷰어·내려받기
        if is_career:
            career_ui.preview(run, final.content)  # 📄 문항별 글자 수·사실 검사·.md/.docx/.hwpx 내려받기
        if is_edu:
            education_ui.preview(edu_ctx, run, final.content)  # 🎓 선생님 미리 보기 / 📝 퀴즈 풀기·채점·레벨업
        if is_voice:
            voice_ui.preview(run)  # 🔍 데이터 점검 표 · 🎁 맞춤 실행 파일(zip)
        if team.disclaimer:
            st.caption(f"ℹ️ {team.disclaimer}")

    if run["status"] in ("awaiting_human", FOLLOWUP_RUNNING):
        render_followup(run)

    st.markdown("#### 👤 최종 결정")
    if run["status"] == FOLLOWUP_RUNNING:
        st.info(f"💬 {name_of(run['root_id'])}이(가) 추가 질문에 답하는 중입니다 — 답이 오면 채택·반려할 수 있습니다.")
        return
    if run["status"] == "awaiting_human":
        options = decision_candidates(run)
        candidates = [a for _, a in options]
        n_rev = len(revisions(run))  # 수정본이 늘면 선택·입력칸을 새 후보 기준으로 다시 채운다
        st.caption(
            "채택할 안을 고르고 필요하면 직접 수정하세요. 결정 내용은 참여한 모든 에이전트에게 교훈으로 피드백됩니다. "
            "결정하지 않고 '결과 버리기'를 누르거나 새 업무를 맡기면 이 결과는 저장되지 않습니다."
        )
        # 선택이 바뀌면 아래 최종 답변 입력란이 해당 안으로 채워지도록 form 밖에 둔다
        idx = st.radio(
            "채택할 안",
            list(range(len(candidates))),
            format_func=lambda i: options[i][0],
            horizontal=True,
            key=f"pick_{run['run_id']}_{n_rev}",
        )
        chosen = candidates[idx]
        with st.form(f"decide_{run['run_id']}"):
            if is_concept:  # 개념 편집 팀: 카탈로그에 들어갈 최종본과 적용 계획을 나눠서 고친다
                concept_entry, concept_plan = concept_ui.decision_fields(chosen.content, f"{run['run_id']}_{n_rev}_{idx}", run)
                edited = chosen.content
            else:
                edited = st.text_area("최종 답변 (필요하면 직접 수정)", value=chosen.content, height=260,
                                      key=f"final_{run['run_id']}_{n_rev}_{idx}")
            score = st.slider("만족도", 1, 5, 4)
            comment = st.text_input("코멘트 (에이전트들에게 전달할 피드백, 선택)")
            c1, c2, c3 = st.columns(3)
            adopt = c1.form_submit_button("✅ 이 안으로 채택", type="primary", width="stretch")
            reject = c2.form_submit_button("❌ 전체 반려", width="stretch")
            discard = c3.form_submit_button("🗑 결과 버리기 (저장 안 함)", width="stretch")
        if discard:
            discard_run(run)
            runs.pop(run_key, None)
            st.rerun()
        plan = None
        if adopt and is_concept:
            plan, problem = concept_ui.check_adoptable(concept_entry, concept_plan)
            if problem:
                st.error(problem)
                return
            edited = concept.replace_final(chosen.content, concept_entry)  # 채택 기록에도 실제 반영본이 남게
        if adopt or reject:
            decision = HumanDecision(
                action="adopt" if adopt else "reject",
                adopted_node_id=chosen.node_id if adopt else None,
                final_answer=edited.strip() if adopt else "",
                edited=bool(adopt and (concept_ui.human_edited(chosen.content, concept_entry, run) if is_concept
                                       else edited.strip() != chosen.content.strip())),
                score=score,
                # 결정 전에 주고받은 문의·수정 요청도 교훈 생성에 쓰이도록 코멘트에 붙인다
                comment="\n\n".join(x for x in (comment.strip(), followup.decision_note(run.get("followups") or [])) if x),
            )
            try:
                submit_decision(run, decision)
            except Exception as e:  # noqa: BLE001
                st.error(f"결정 반영 중 오류: {type(e).__name__}: {e}")
                return
            if adopt and is_concept:
                # 📚 채택한 최종본을 카탈로그 파일에 반영 (로컬만 — 커밋·푸시는 아래 버튼)
                try:
                    if concept_ctx is None:
                        raise ValueError("카탈로그 폴더를 찾지 못했습니다 (사이드바 경로 확인)")
                    concept_ui.apply_adopted(concept_ctx, run, concept_entry, plan)
                except (ValueError, KeyError) as e:
                    run["concept_error"] = f"카탈로그 반영 실패: {e} — 파일은 바뀌지 않았습니다."
            st.rerun()
        return

    decision: HumanDecision = run["decision"]
    if decision.action == "adopt":
        edited_mark = " · ✍️ 직접 수정" if decision.edited else ""
        st.success(f"✅ {name_of(decision.adopted_node_id)} 안 채택{edited_mark} · 만족도 {decision.score}/5 · 저장됨")
        if is_concept:
            concept_ui.adopted_section(concept_ctx, run)  # 📚 카탈로그 반영 결과 → 💾 커밋 → 🚀 푸시
        else:
            with st.container(height=300, border=True):
                st.markdown(decision.final_answer)
    else:
        st.warning(f"❌ 전체 반려 · 만족도 {decision.score}/5 · 저장됨")
    if decision.comment:
        st.caption(f"코멘트: {decision.comment}")
    saved_files = run.get("saved_files") or []
    if decision.action == "adopt":
        # 저장 결과를 분명히 — 어디에 무엇을 저장했는지, 실패했으면 경고 상자 (예전에는 실패가 '참고 기록'에만 조용히 남았다)
        if run.get("save_error"):
            st.warning(f"⚠️ {run['save_error']}  \n아래 내려받기 버튼이나 결과 상자의 ⬇ 버튼으로 받아 두세요.")
        if saved_files:
            folder = Path(saved_files[0]).parent
            shown = folder.relative_to(BASE_DIR) if folder.is_relative_to(BASE_DIR) else folder
            st.info(f"💾 결과 파일 {len(saved_files)}개를 `{shown}` 에 저장했습니다 — 사이드바 '📂 저장된 결과 파일'에서도 받을 수 있습니다.")
        elif not run.get("save_error"):
            st.warning("⚠️ 저장한 결과 파일이 없습니다 — '참고 기록'을 확인하세요.")
    for file in saved_files:
        path = Path(file)
        c1, c2 = st.columns([4, 1])
        c1.caption(f"📁 저장됨: `{path.relative_to(BASE_DIR) if path.is_relative_to(BASE_DIR) else path}`")
        if path.exists():
            c2.download_button("⬇ 받기", data=path.read_bytes(), file_name=path.name, key=f"dl_now_{path.name}",
                               mime=MIME.get(path.suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                               width="stretch")
    st.markdown("##### 📚 에이전트별 피드백 (다음 업무부터 프롬프트에 반영)")
    # 새 교훈마다 '⏸ 끄기' — 교훈은 승인 단계 없이 바로 켜지므로, 문장을 본 자리에서 끌 수 있게 한다
    prompt_ui.render_new_lessons(team, run["lessons"], run["run_id"], run.get("merged") or [], key=f"new_{run['run_id']}")
    # 이번 업무의 교훈 가운데 공개 knowledge/ 로 내보내지 않은 것 (core/feedback_sync.py — 전체 목록은 knowledge/교훈.md 머리에)
    held = [w for w in (storage.last_feedback_sync or {}).get("held", []) if w["run_id"] == run["run_id"]]
    if held_note := withheld_note(held):
        st.caption(held_note)
    if run.get("merged"):  # 새 교훈과 겹친 옛 교훈 — 자동으로 합쳐 강조했다 (되돌리기 가능)
        prompt_ui.render_merged(team, run["merged"], key=run["run_id"])
    if run.get("cleanup"):  # 새 교훈과 충돌하는 옛 교훈 — 사용자가 고르기 전에는 아무것도 바꾸지 않는다
        st.markdown("##### ⚖️ 서로 어긋나는 피드백 — 어느 쪽을 따를지 골라 주세요")
        prompt_ui.render_cleanup(team, run["cleanup"], key=run["run_id"])
    # 결정까지 끝난 업무는 닫으면 화면이 처음 상태(입력칸이 맨 위)로 돌아간다 — 기록은 사이드바 '🕘 지난 업무'에 남는다
    if st.button("✖ 이 결과 닫고 새 업무 시작", key=f"close_{run['run_id']}"):
        runs.pop(run_key, None)
        st.rerun()


# ════════════════════════════════════════════════════════════════════
# 진행 단계 표시 · 지난 업무 창 · 브라우저 탭 제목
# ════════════════════════════════════════════════════════════════════
def render_stages(run: dict) -> None:
    """🎯 요청 정리 → … → 👤 결정 — 지금 어디까지 왔는지 한 줄로."""
    now = stage_of(run)
    skipped = skipped_stages(run)  # ⚡ 빠른 답 — 팀장 혼자라 분배·검토·통합은 건너뜀
    pills = []
    for i, label in enumerate(STAGES):
        state = "done" if i < now else ("now" if i == now and not run["error"] else "todo")
        if i in skipped:
            state, label = "todo", label + " (건너뜀)"
        elif i == now and run["error"]:
            state, label = "fail", label + " ⚠️"
        pills.append(f"<span class='ao-step ao-step-{state}'>{'✓ ' if state == 'done' else ''}{html.escape(label)}</span>")
    st.markdown("<div class='ao-steps'>" + "<span class='ao-step-sep'>›</span>".join(pills) + "</div>",
                unsafe_allow_html=True)


def node_label(node_id: str, tid: str | None = None) -> str:
    """지금 조직도에 없는 에이전트(지난 기록)도 이름을 보여 준다. tid = 그 기록의 팀 (부서의 다른 팀일 수 있다)."""
    info = dept_infos.get(tid or team_id)
    return info.name(node_id) if info and node_id in info.nodes else node_id


@st.dialog("🕘 지난 업무", width="large")
def history_dialog(run_id: str) -> None:
    row = storage.get_run(run_id)
    if row is None:
        st.warning("기록을 찾지 못했습니다 (삭제됨).")
        return
    decision: HumanDecision | None = row["decision"]
    tid = storage.team_for(row["team_id"], row["question"])  # 옛 팀 id → 지금 팀
    st.caption(f"{row['created_at'].replace('T', ' ')} · {team_names.get(tid, tid)} · 문의 대상 {node_label(row['root_id'], tid)} · "
               f"단계 {len(row['steps'])}개")
    st.markdown(f"**Q.** {row['question'] if len(row['question']) <= 600 else row['question'][:600] + '…'}")
    if decision and decision.action == "adopt":
        st.success(f"✅ {node_label(decision.adopted_node_id, tid)} 안 채택" + (" · ✍️ 직접 수정" if decision.edited else "")
                   + f" · 만족도 {decision.score}/5")
        with st.container(height=380, border=True):
            st.markdown(decision.final_answer)
        st.download_button("⬇ 이 결과 받기 (.md)", data=decision.final_answer, file_name=f"{tid}_{run_id[:8]}.md",
                           mime="text/markdown", key=f"hist_dl_{run_id}")
        if tid in teams_by_id and voice_ui.FEATURE in teams_by_id[tid].features:
            voice_ui.history_download(RESULTS_DIR, tid, run_id)  # 🎁 채택 때 저장한 맞춤 Colab 묶음
    elif decision:
        st.warning(f"❌ 전체 반려 · 만족도 {decision.score}/5")
    if decision and decision.comment:
        st.caption(f"코멘트: {decision.comment}")
    if tid in teams_by_id and concept_ui.CONCEPT_FEATURE in teams_by_id[tid].features:
        concept_ui.history_listen(RESULTS_DIR / tid, run_id)  # 🎧 이 업무로 만든 듣기용 MP3
    turns, problem = saved_followups(run_id)  # 💬 결정 전에 주고받은 문의·수정 요청 (보기만)
    if problem:
        st.caption(f"💬 {problem}")
    if turns:
        with st.expander(f"💬 결정 전 문의·수정 요청 ({len(turns)}번) — 수정본·부서장 검토"):
            for t in turns:
                box = render_turn(t, "부서장", fold=False)
                if t.revised:  # 채택하지 않은 수정본도 나중에 확인할 수 있게 (어느 글을 보고 결정했는지)
                    box.download_button(f"⬇ 수정본 v{t.version} 받기 (.md, {len(t.content):,}자)", data=t.content,
                                        file_name=f"{tid}_{run_id[:8]}_v{t.version}.md", mime="text/markdown",
                                        key=f"hist_rev_{run_id}_{t.version}")
    names_here = {nid: dept_infos[tid].name(nid) for nid in dept_infos[tid].nodes} if tid in dept_infos else {}
    run_control_ui.render_history(storage.get_monitor(run_id), names_here)  # ⏱ 호출 기록
    lessons = [l for l in storage.list_lessons(row["team_id"]) if l["run_id"] == run_id]
    if lessons:
        st.markdown("##### 📚 이 업무에서 생긴 교훈")
        for l in lessons:
            st.markdown(f"- **{node_label(l['agent_id'], tid)}** {'👍' if l['kind'] == 'praise' else '🔧'} {l['lesson']}")


def set_tab_title() -> None:
    """브라우저 탭 제목에 진행 상황 표시 — 다른 탭에서 일하다가도 끝난 것을 알 수 있게."""
    n_running = sum(is_running(r) for r in runs.values())
    n_waiting = sum(r["done"] and r["status"] == "awaiting_human" for r in runs.values())
    title = ("⏳ 진행 중 · " if n_running else "") + (f"🔔 결정 대기 {n_waiting} · " if n_waiting else "") + "Agent Office"
    # Streamlit 이 다시 그릴 때마다 원래 제목으로 되돌리므로, 부모 창에서 1초마다 맞춰 준다
    frame_ui.html_frame(
        "<script>const P = window.parent; P.__aoTitle = " + json.dumps(title) + ";"
        "if (!P.__aoTimer) { P.__aoTimer = new P.Function('if (window.__aoTitle && document.title !== window.__aoTitle)"
        " document.title = window.__aoTitle;'); P.setInterval(P.__aoTimer, 1000); } P.__aoTimer();</script>",
        height=0,
    )


# ════════════════════════════════════════════════════════════════════
# 본문 ① 문의 대상
# ════════════════════════════════════════════════════════════════════
st.title(f"🏢 {dept.emoji} {dept.name}")
prompt_ui.configure(prompt_ui.Ctx(storage=storage, ranks=ranks, models=models, budget=lesson_budget(settings),
                                  verification_cfg=verification_cfg))
DEPT_TEAMS = [teams_by_id[t] for t in dept.teams]
prompt_ui.budget_warning(DEPT_TEAMS, "아래 '📜 프롬프트·📚 교훈 보기'를 켜고 '📚 교훈 관리'")
headcounts = {tid: len(dept_infos[tid].nodes) for tid in dept.teams}
st.caption(f"👔 **{dept_head.name}**에게 맡기면 알맞은 팀을 골라 넘기고, 그 팀의 팀장이 팀원에게 나눠 일합니다 · "
           f"부서원 {sum(headcounts.values()) + 1}명 (부서장 1 · " + " · ".join(f"{team_names[t]} {n}" for t, n in headcounts.items())
           + ") · 회의실·자료실은 부서 공용")


def see_team(tid: str) -> None:
    """부서 안에서 '지금 보는 팀' 바꾸기 (콜백) — 그 팀의 업무·결과·결정·호출 모니터를 아래에서 본다."""
    st.session_state[TEAM_KEY] = tid


if len(dept.teams) > 1:
    # 부서의 팀마다 지금 상태 — 누르면 그 팀 업무를 본다 (사무실 그림에서 다른 팀 사람을 눌러도 된다)
    team_cols = st.columns(len(dept.teams))
    for col, tid in zip(team_cols, dept.teams):
        r = open_run_of(tid)
        state = ("○ 쉬는 중" if not r else "💬 추가 질문 중" if r["status"] == FOLLOWUP_RUNNING
                 else "⏳ 진행 중" if not r["done"] else "⚠️ 오류" if r["error"]
                 else step_mode.wait_label(r) if r["status"] == "step_check" else "👤 결정 대기" if r["status"] == "awaiting_human"
                 else "✅ 결정함")
        col.button(f"{'👁 ' if tid == team_id else ''}{team_names[tid]} · {state}", key=f"see_team_{tid}",
                   type="primary" if tid == team_id else "secondary", on_click=see_team, args=(tid,), width="stretch",
                   help="이 팀의 업무 진행·결과·결정을 아래에서 봅니다")

TARGET_KEY = f"target_{team_id}"
if st.session_state.get(TARGET_KEY) not in nodes:
    st.session_state[TARGET_KEY] = org.id  # 기본은 조직도 맨 위(supervisor)
with st.expander(f"🎯 {team.name} 문의 대상 — 기본은 팀장 (팀장이 팀원에게 나눠 줍니다)"):
    target = st.radio(
        "문의 대상 (고른 에이전트가 supervisor 가 되어 그 아래 팀이 일합니다)",
        options=[n.id for n in org.walk()],
        format_func=name_of,
        horizontal=True,
        key=TARGET_KEY,
    )
run_key = (team_id, target)
active_ids = run_members(org, target, runs.get(run_key))  # ⚡ 빠른 답이면 문의 대상 한 명만 일한다
FOCUS_KEY, CLICK_KEY, PENDING_FOCUS_KEY = f"focus_{team_id}", f"last_click_{team_id}", f"pending_focus_{team_id}"
# 기본은 '아무 에이전트도 고르지 않음' — 조직도와 질문만 보이고, 칸을 누른 에이전트의 내용만 펼친다
NO_FOCUS = "__none__"
st.session_state.setdefault(FOCUS_KEY, NO_FOCUS)
# 위젯이 그려진 뒤에는 그 값을 바꿀 수 없으므로, 제출 시 정한 포커스는 다음 실행 맨 앞에서 반영한다
if PENDING_FOCUS_KEY in st.session_state:
    st.session_state[FOCUS_KEY] = st.session_state.pop(PENDING_FOCUS_KEY)
# 에이전트 패널의 상태 배지 스타일 (조직도는 iframe 안이라 CSS 를 따로 가진다)
st.markdown(
    "<style>.ao-badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.85rem;font-weight:600}"
    ".ao-b-working{background:#FFF0B3;color:#7A5200;animation:ao-pulse 1.2s ease-in-out infinite}"
    ".ao-dots i{display:inline-block;width:5px;height:5px;margin-left:3px;border-radius:50%;background:currentColor;"
    "animation:ao-blink 1.4s infinite both}.ao-dots i:nth-child(2){animation-delay:.2s}.ao-dots i:nth-child(3){animation-delay:.4s}"
    "@keyframes ao-pulse{0%,100%{opacity:1}50%{opacity:.55}}@keyframes ao-blink{0%,80%,100%{opacity:.2}40%{opacity:1}}"
    # 진행 단계 줄 (render_stages) — 밝은/어두운 테마 모두에서 보이도록 반투명 색
    ".ao-steps{display:flex;flex-wrap:wrap;align-items:center;gap:4px;margin:2px 0 6px}"
    ".ao-step{padding:2px 10px;border-radius:999px;font-size:.8rem;white-space:nowrap}"
    ".ao-step-done{background:rgba(54,179,126,.18);color:#1F845A}"
    ".ao-step-now{background:#FFF0B3;color:#7A5200;font-weight:700;animation:ao-pulse 1.2s ease-in-out infinite}"
    ".ao-step-todo{background:rgba(127,127,127,.12);color:rgba(127,127,127,.95)}"
    ".ao-step-fail{background:rgba(222,53,11,.15);color:#DE350B;font-weight:700}"
    ".ao-step-sep{color:rgba(127,127,127,.7)}</style>",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════
# 본문 ② 실시간 영역 — 작업 중에는 1초마다 이 부분만 다시 그린다 (st.fragment)
# ════════════════════════════════════════════════════════════════════
HEAD_PANEL_KEY = f"head_panel_{dept_id}"


def pick_agent(key: str) -> None:
    """사무실·조직도에서 누른 사람 ('팀 id/팀원 id' 또는 부서장) — 같은 팀이면 그 사람 패널, 다른 팀이면 그 팀 업무로 바꿔서."""
    tid, nid = office.split_key(key)
    if nid == office.HEAD:
        st.session_state[HEAD_PANEL_KEY] = True
        st.session_state[FOCUS_KEY] = NO_FOCUS
        st.rerun(scope="fragment")
    st.session_state.pop(HEAD_PANEL_KEY, None)
    if tid == team_id:
        st.session_state[FOCUS_KEY] = nid
        st.rerun(scope="fragment")
    if tid in dept.teams:
        st.session_state[TEAM_KEY] = tid
        st.session_state[f"pending_focus_{tid}"] = nid
        st.rerun()  # 지금 보는 팀이 바뀌면 화면 전체(업무 입력·결과·모델)를 그 팀으로


def render_head_panel() -> None:
    """👔 부서장을 누르면 — 하는 일·관점·모델·부서 팀 상태."""
    model, source = building_ui.head_model(models, dept_store, dept.id, dept_heads.dept_private(dept, teams_by_id))
    with st.container(border=True):
        st.markdown(f"#### 👔 {dept_head.name} · {dept.emoji} {dept.name}")
        st.caption(f"🧭 요청을 읽고 맡을 팀을 고릅니다 · ⚖️ 이 부서 모든 팀의 최종 답변을 비평합니다 · 모델 {model} — {source}")
        st.markdown(f"**관점** — {dept_head.persona}")
        for tid in dept.teams:
            r = open_run_of(tid)
            st.markdown(f"- **{team_names[tid]}** — " + (short(run_title(r), 50) + (" · ⏳ 진행 중" if not r["done"] else " · 끝남")
                                                         if r else "쉬는 중"))
        with st.expander("🖼 부서장 얼굴 그림 바꾸기"):
            st.caption("png·jpg·webp, 5MB 이하. 가운데를 정사각형으로 잘라 저장합니다. " + FACE_NOTE)
            face = st.file_uploader("얼굴 그림", type=settings.get("avatar", {}).get("allowed_ext", ["png", "jpg", "jpeg", "webp"]),
                                    key=f"up_head_{dept.id}")
            avatar_buttons(HEAD_FOLDER, dept.id, face, reset_label="↩ 도트 머리로")


def render_live() -> None:
    run = runs.get(run_key)
    try:
        est = run_progress(run)
    except Exception:  # noqa: BLE001 — 추정이 화면을 막지 않게
        est = None
    if est is not None:  # 사무실·조직도 위에 짧게 — '62% · 약 3분 남음'
        st.caption(f"📊 {team.name} — {'💬 추가 질문 ' if est.phase == 'followup' else ''}{est.short()}")

    if office_ui.view_picker() == office_ui.OFFICE:
        # 🏢 부서 사무실 (부서원 전원) + 🖥️ 커맨드 센터 — 캐릭터를 누르면 그 에이전트로 (다른 팀이면 그 팀 업무로)
        c_office, c_cc = st.columns([5, 2])  # 사무실을 넓게 — 부서원이 많아도 이름표·말풍선이 읽히게
        with c_office:
            views = [dept_infos[tid].view(*dept_run_of(tid)) for tid in dept.teams]
            focus_now = st.session_state[FOCUS_KEY]
            picked = office_ui.render_dept_office(
                dept, views, head_name=dept_head.name, head_about=f"부서장 — 🧭 팀 배정 · ⚖️ 비평. {dept_head.persona}",
                focus=office.HEAD if st.session_state.get(HEAD_PANEL_KEY) else
                office.agent_key(team_id, focus_now) if focus_now != NO_FOCUS else "", active_team=team_id,
                head_face=office_faces(HEAD_FOLDER, [dept.id]).get(dept.id, ""))
        with c_cc:
            st.caption(f"🖥️ 커맨드 센터 — 지금 보는 팀: **{team.name}**")
            command_center_ui.render(office_ctx, run, target, active_ids)
        if picked:
            pick_agent(picked)
    else:
        # 🗂 부서 조직도 (부서장 → 팀장 → 팀원) — 칸을 누르면 그 에이전트로 (다른 팀이면 그 팀 업무로)
        focus_now = st.session_state[FOCUS_KEY]
        clicked = click_detector(chart_html(office.HEAD if st.session_state.get(HEAD_PANEL_KEY) else
                                            office.agent_key(team_id, focus_now) if focus_now != NO_FOCUS else ""),
                                 key=f"chart_{dept_id}")
        chart_click_key = f"last_click_{dept_id}"
        if clicked and clicked.startswith(NODE_LINK) and clicked != st.session_state.get(chart_click_key):
            st.session_state[chart_click_key] = clicked
            pick_agent(clicked[len(NODE_LINK):])
        if st.toggle("🖥️ 커맨드 센터", key=f"cc_open_{team_id}"):
            command_center_ui.render(office_ctx, run, target, active_ids)
    if st.session_state.get(HEAD_PANEL_KEY):
        render_head_panel()

    # 선택지 이름은 고정(에이전트 이름)으로 둔다 — 진행 상태를 이름에 넣으면 1초마다 선택지가 바뀌어 선택이 풀릴 수 있다
    focus = st.selectbox("🔎 에이전트 보기 (조직도의 칸을 눌러도 됩니다)", [NO_FOCUS, *[n.id for n in org.walk()]],
                         format_func=lambda n: "— 고르지 않음 (질문만 보기) —" if n == NO_FOCUS else name_of(n), key=FOCUS_KEY)

    if run:
        pending = run.get("followup_pending") or {}
        elapsed = int(time.time() - pending.get("started_at", run["started_at"]))
        doing = "💬 추가 질문 답하는 중" if pending else "⏳ 진행 중"
        if not run["done"]:
            progress = f"{doing} {elapsed // 60}분 {elapsed % 60}초" if elapsed >= 60 else f"{doing} {elapsed}초"
        else:
            progress = "⚠️ 오류로 멈춤" if run["error"] else ("👤 결정을 기다리는 중" if run["status"] == "awaiting_human" else "✅ 완료")
        if run.get("restored"):
            progress += " (서버를 다시 켜서 되살린 업무)"
        done_steps = len([s for s in run["steps"] if s.kind != "plan"])
        # 질문 요약 — 개념 편집 팀은 질문에 초안·관련 항목이 길게 들어가므로 개념명과 판정만 보여 준다
        info = run.get("concept")
        if info:
            how = "✏️ 수정 — " + info["target"] if info.get("target") else "🆕 추가"
            question = f"**{info['title']}** · {how}"
        else:
            question = run["question"] if len(run["question"]) <= 300 else run["question"][:300] + "…"
        with st.container(border=True):
            st.markdown(f"**Q.** {question}")
            render_stages(run)
            if est is not None:  # 📊 진행률·남은 시간 (추정 — 재시도·비평 반려로 단계가 늘면 다시 계산)
                run_control_ui.render_progress(est)
            st.caption(f"{progress} · 완료된 단계 {done_steps}개 — 조직도에서 에이전트를 누르면 그 에이전트가 한 일과 지금 작성 중인 내용을 볼 수 있습니다."
                       + (" 새로 고침하거나 다른 팀을 봐도 작업은 계속됩니다." if not run["done"] else ""))
            run_control_ui.render_summary(rc_ctx, run)  # ⏱ 모델 호출 한 줄 요약 + ⚠️ 응답 없음
        run_control_ui.render_monitor(rc_ctx, run)  # ⏱ 호출 모니터 (진행 중·조작 / 시간표 / 요약 / 개입 기록)

    if focus != NO_FOCUS:
        st.session_state.pop(HEAD_PANEL_KEY, None)
        render_agent_panel(focus, run)

    if run:
        has_map = ROUTE_MAP in team.features
        # 전체 타임라인은 원할 때만 펼친다 (기본은 조직도·질문만 — 실시간으로 늘어나는 글이 화면을 채우지 않게)
        if not st.toggle("📜 전체 진행·근거 자료 보기", key=f"show_all_{team_id}"):
            return
        tabs = st.tabs(["📜 전체 진행", "🎯 브리프·근거 자료", *(["🗺 여행 지도"] if has_map else [])])
        tab_all, tab_ctx = tabs[0], tabs[1]
        if has_map:
            with tabs[2]:
                render_route_tab(run)
        with tab_all, st.container(height=560):
            st.markdown(f"**Q.** {run['question']}")
            for step in run["steps"]:
                render_step(step, run["root_id"])
            # 동시에 작성 중인 실무자 모두 (백그라운드 스레드가 바꾸는 중이므로 복사본으로 순회)
            for nid, text in list(run["drafting"].items()):
                with st.chat_message("assistant", avatar=avatar_for_chat(nid, working=True)):
                    st.markdown(f"**{name_of(nid)}** · ✍️ 작성 중\n\n{text}▌")
            for entry in call_monitor.interventions(run["run_id"]):  # 사람이 개입한 기록 (누가·무엇을·언제)
                st.caption(f"👤 {time.strftime('%H:%M:%S', time.localtime(entry['ts']))} · {entry['who']} · "
                           f"{entry['what']} — {entry['detail']}")
        with tab_ctx, st.container(height=560):
            render_brief(run.get("brief"))
            render_tools(run.get("tools") or [])
            render_web(run.get("web"))
            if run["notes"]:
                with st.expander("참고 기록"):
                    for note in run["notes"]:
                        st.text(note[:500])


NOTICE_KEY = "ao_notices"


def watch_run_state(full_pass: bool) -> None:
    """어느 팀이든 업무가 끝나거나(→ '최종 결정' 표시·알림) 지도 만들기가 끝나면(→ 자동 갱신 멈춤) 화면 전체를 다시 그린다.

    다시 그리는 것은 1초 자동 갱신(진행 영역만 다시 실행)이 변화를 알아챘을 때만이다. 화면 전체를 그리는 번에는 st.rerun() 하지 않는다 —
    그 번은 버튼을 누른 번일 수 있고, st.rerun() 은 방금 누른 버튼을 지워 버려서 업무가 끝난 직후의 첫 클릭
    (✏️ 다시 하기·채택·💬 보내기 등)이 아무 일도 하지 않게 됐다 (2026-11-13, GitHub 검사에서 가끔 실패하던 원인).
    화면 전체를 그리는 도중에 상태가 바뀌었으면(그리기 시작할 때와 다름) 기록하지 않고 두어, 다음 1초 갱신이 알아채 다시 그리게 한다.
    """
    changed = False
    for run in list(runs.values()):
        state_key = f"live_state_{run['run_id']}"
        state_now = run_state(run)
        previous_state = st.session_state.get(state_key)
        if previous_state != state_now:
            if full_pass and drawn_states.get(run["run_id"]) != state_now:
                continue  # 이번 그리기 도중에 바뀜 — 위쪽은 옛 상태로 그려졌다. 자동 갱신은 그리기 시작할 때의 상태로 켜져 있다
            st.session_state[state_key] = state_now
            if previous_state is not None:
                changed = True
                if state_now[0] and not previous_state[0]:
                    st.session_state.setdefault(NOTICE_KEY, []).append(run["run_id"])
    if changed and not full_pass:
        st.rerun()


current = runs.get(run_key)
running = is_running(current)
any_running = any(is_running(r) for r in runs.values())  # 다른 팀 업무가 끝나는 것도 알아채도록


def live_area() -> None:
    full_pass = st.session_state.pop("ao_full_pass", False)  # 진행 영역이 오류로 멈춰도 다음 1초 갱신이 '전체 그리기'로 착각하지 않게 먼저 꺼낸다
    render_live()
    watch_run_state(full_pass)  # 전체 진행을 접어 둔 상태(render_live 가 일찍 끝남)에서도 완료를 감지해야 한다


# ════════════════════════════════════════════════════════════════════
# 본문 ③-1 부서별 모델 선택 — 부서 → 👔 부서장(비평가·🧭 팀 배정) → 팀 → 팀원 (dept_models_ui.py)
# ════════════════════════════════════════════════════════════════════


def render_member_models() -> None:
    dept_ctx.running = running
    # 제목은 팀이 바뀔 때만 바뀐다 — 제목이 바뀌면 Streamlit 이 새 상자로 보고 접어 버린다 (고를 때마다 닫히지 않게)
    with st.expander(f"🎛 부서별 모델 선택 — {dept.emoji} {dept.name}"):
        dept_models_ui.render_dept(dept_ctx, dept, "team", team_id)
        if st.toggle("➕ 직접 입력 · 🔄 모델 목록 새로 고침", key=f"member_catalog_{team_id}"):
            models_ui.render(models_ctx, "member")


# ════════════════════════════════════════════════════════════════════
# 본문 ④ 업무 맡기기 — 팀 업무 양식 또는 자유 질문
# ════════════════════════════════════════════════════════════════════
web_available = WEB_SEARCH_TOOL in team.tools


def render_field(field: TaskField, key: str):
    """업무 양식의 입력칸 하나를 그린다. 값이 없으면 None 또는 빈 문자열."""
    label = field.label + (" *" if field.required else "")
    if field.type == "select":
        index = field.options.index(field.default) if field.default in field.options else 0
        return st.selectbox(label, field.options, index=index, key=key, help=field.help or None)
    if field.type == "number":
        value = float(field.default) if field.default is not None else None
        return st.number_input(label, value=value, min_value=0.0, step=1.0, key=key,
                               placeholder=field.placeholder or None, help=field.help or None)
    if field.type == "date":
        picked = st.date_input(label, value=None, key=key, format="YYYY-MM-DD", help=field.help or None)
        return picked.isoformat() if picked else None
    if field.type == "textarea":
        return st.text_area(label, value=str(field.default or ""), key=key, height=80,
                            placeholder=field.placeholder, help=field.help or None)
    if field.type == "checkbox":
        return st.checkbox(field.label, value=bool(field.default), key=key, help=field.help or None)
    if field.type == "file":
        # 값 = 업로드한 파일 객체(multiple 이면 목록) → '맡기기'를 누르면 store_uploads 가 data/uploads/ 에 저장하고 경로로 바꾼다
        return st.file_uploader(label, type=field.options or None, key=key, help=field.help or None,
                                accept_multiple_files=field.multiple)
    return st.text_input(label, value=str(field.default or ""), key=key, placeholder=field.placeholder, help=field.help or None)


def warn_chosen_off() -> None:
    """이번 업무에 참여할 팀원 중 고른 모델이 꺼진 사람이 있으면 맡기기 전에 알린다 (시간을 쓰기 전에)."""
    lines, server_off = [], False
    for nid in [n.id for n in subtree(org, target).walk()]:
        off = chosen_off(nid)
        if not off:
            continue
        server_off |= off[1] == llm_factory.FREE_SERVER_OFF
        fails = not llm_factory.available_candidates(member_chains[nid], models)
        lines.append(f"- **{name_of(nid)}** · {off[0]} — {off[1]} → "
                     + ("이 팀원은 실패합니다 (유료 모델로 넘어가지 않음)" if fails else "대안 모델로 진행"))
    if lines:
        hint = ("FreeLLMAPI 는 Docker Desktop 을 켜면 자동으로 다시 켜집니다. 또는 '🎛 팀원 모델 선택'에서 모델을 바꾸세요."
                if server_off else "'🎛 팀원 모델 선택'에서 모델을 바꿀 수 있습니다.")
        st.warning("⛔ 고른 모델이 꺼져 있는 팀원이 있습니다.\n\n" + "\n".join(lines) + "\n\n" + hint)


SCOPE_LOG = DATA_DIR / "scope_log.jsonl"  # 자유 질문 범위 판단 기록 (범위 기준을 다듬을 때 본다)


def check_scope(question: str, extra: str = "") -> dict:
    """자유 질문이 이 팀 범위인지 (core/scope.py) — 낱말로 분명하면 바로, 애매하면 🧭 부서장 배정 1회. 판단은 기록한다.
    extra = 📎 첨부 파일 이름 한 줄 — 애매해서 부서장 배정으로 갈 때만 질문 뒤에 붙는다."""
    last = ""
    if current and current["done"] and current["team_id"] == team_id:
        final = final_answer(current)
        last = current["question"] + "\n" + (final.content if final else "")  # 직전 결과에 대한 짧은 후속 질문은 봐 준다
    with st.spinner("🧭 이 팀이 맡을 질문인지 확인하는 중…"):
        decision = team_scope.check(question, team, teams, models, last_text=last, extra=extra)
    team_scope.log_decision(SCOPE_LOG, team, question, decision)
    return decision


def cc_scope_check(question: str) -> dict:
    """🖥️ 커맨드 센터 한 줄 업무 — 자유 질문과 같은 범위 확인. 범위 밖이면 터미널에 보일 안내 글·맞는 팀 이름을 붙인다."""
    decision = check_scope(question)
    if not decision["in_scope"]:
        decision["message"] = team_scope.blocked_message(decision, team, teams).replace("**", "")
        decision["team_name"] = team_names.get(decision["team_id"], decision["team_id"])
    return decision


def cc_redirect(other_id: str, question: str, decision: dict) -> None:
    """커맨드 센터에서 '➡️ 맞는 팀에 맡기기' — 그 팀 화면으로 가서 곧바로 시작 (부서장 배정과 같은 길, building_ui)."""
    how = "부서장 모델" if decision.get("stage") == "router" else "낱말 확인"
    attach_ui.clear()  # 터미널 한 줄에는 첨부가 없다 — 창구에 남아 있던 첨부가 따라가지 않게
    building_ui.navigate({"kind": "team", "id": other_id, "question": question, "start": True,
                          "assigned": {"head": "🧭 범위 확인", "reason": decision.get("reason", ""), "how": how,
                                       "model": decision.get("model", ""), "changed": False}})


def go_to_scope_team(block_key: str) -> None:
    """'◇◇팀으로 가서 질문하기' — 그 팀 화면으로 옮기고 자유 질문 칸에 같은 질문을 채운다 (콜백)."""
    block = st.session_state.pop(block_key, None)
    if block:
        go_to_team(block["team_id"], block["question"])


def render_scope_block(block_key: str) -> None:
    """범위 밖 질문 안내 — 맞는 팀으로 가기 / 질문 고치기. ('그래도 실행'은 두지 않는다 — 각 팀은 자기 분야만)"""
    block = st.session_state.get(block_key)
    if not block:
        return
    other = next((t for t in teams if t.id == block["team_id"]), None)
    if other is None:
        st.session_state.pop(block_key, None)
        return
    st.error("🚫 " + team_scope.blocked_message(block, team, teams))
    st.caption(f"이유: {block['reason']}" + (f" · {block['note']}" if block.get("note") else ""))
    b1, b2 = st.columns(2)
    b1.button(f"➡️ {other.name}으로 가서 질문하기", type="primary", key=f"scope_go_{team_id}",
              on_click=go_to_scope_team, args=(block_key,))
    b2.button("✏️ 질문 고치기", key=f"scope_edit_{team_id}", on_click=lambda: st.session_state.pop(block_key, None))


DEPT_STEP = f"dept_{dept_id}"  # 👔 부서장에게 맡길 때의 '🔀 단계마다 확인' (run_control_ui.step_key)


def on_task_pick() -> None:
    """부서 업무 목록에서 팀 업무를 고르면 그 팀이 '지금 보는 팀'이 된다 (콜백 — 위젯을 그리기 전에 실행)."""
    pick = st.session_state.get(TASK_KEY, HEAD_TASK)
    if pick != HEAD_TASK:
        st.session_state[TEAM_KEY] = pick.split(":", 1)[0]


def task_label(pick: str) -> str:
    if pick == HEAD_TASK:
        return f"👔 부서장에게 맡기기 — {dept_head.name}이(가) 알맞은 팀을 골라 줍니다"
    tid, tk = pick.split(":", 1)
    t = teams_by_id[tid]
    return f"{t.name} › " + ("💬 자유 질문" if tk == FREE_FORM else next(x.title for x in t.tasks if x.id == tk))


def take_assigned() -> dict:
    """👔 부서장이 배정하고 '▶ 바로 맡기기'를 누른 요청 (building_ui) — 부서장 창구의 '🔀 단계마다 확인'을 그대로. 없으면 {}."""
    assigned = building_ui.pop_assigned(team_id, web_available)
    if assigned:
        assigned["step_mode"] = bool(st.session_state.get(run_control_ui.step_key(DEPT_STEP)))
        assigned["quick"] = bool(st.session_state.get(run_control_ui.quick_key(DEPT_STEP)))
    return assigned


def vision_chains() -> list:
    """📎 첨부 그림을 읽을 모델 후보 — 이번 업무에 참여할 팀원들의 모델 (아래 직급부터)."""
    return [member_chains[n.id] for n in reversed(list(subtree(org, target).walk()))]


def render_task_input() -> dict:
    """업무 입력칸을 그리고, '맡기기'를 누른 경우 워크플로우로 넘길 요청(dict)을 돌려준다 (안 누르면 빈 dict).

    부서 업무 목록: 맨 위 '👔 부서장에게 맡기기'(기본) → 부서장이 팀을 골라 넘긴다 (building_ui.head_desk).
    그 아래 팀별로 묶은 팀 업무(양식)·자유 질문 → 고르면 그 팀으로 바로 (부서장을 거치지 않음)."""
    request: dict = {}  # 업무 양식이든 자유 질문이든 여기에 모은다
    st.markdown(f"#### 💬 {dept.emoji} {dept.name}에 업무 맡기기")
    if education_ui.is_education(dept_id):
        education_ui.courses_panel(edu_ctx)  # 📚 내 과목 — 고르면 아래 업무 양식의 과목 칸이 채워진다
    options = [HEAD_TASK] + [f"{tid}:{x}" for tid in dept.teams for x in [*(t.id for t in teams_by_id[tid].tasks), FREE_FORM]]
    pick = st.selectbox("📋 부서 업무 목록 (팀별로 묶여 있습니다 — 부서장에게 맡기거나 팀 업무를 직접 고르세요)", options,
                        format_func=task_label, key=TASK_KEY, on_change=on_task_pick)
    if pick == HEAD_TASK:
        run_control_ui.step_mode_toggle(DEPT_STEP)  # 🔀 단계마다 확인 — 배정된 팀의 업무에 적용
        run_control_ui.quick_toggle(DEPT_STEP)  # ⚡ 빠른 답 (팀장 혼자) — 배정된 팀의 팀장이 혼자 답한다
        with st.container(border=True):
            building_ui.head_desk(dept, teams_by_id, models, dept_store, teams, go_to_dept, DATA_DIR)
        # 배정된 요청의 📎 첨부에 그림·스캔 PDF 가 있으면 여기서 글자를 확인한 뒤 시작한다 (없으면 그대로 시작)
        request = attach_ui.vision_step(take_assigned(), team_id, "assigned", models, vision_chains())
        return career_ui.web_step(request, team_id, "assigned", models) if is_career else request  # 질문 속 주소 → 승인 후 읽기
    mode = pick.split(":", 1)[1]
    st.caption(f"👔 {dept_head.name} → **{team.name}** · 직접 고른 업무 — 부서장 배정 없이 이 팀의 {name_of(target)}에게 바로 맡깁니다")
    if is_voice:
        voice_ui.tools_panel(team)  # 🧰 모델 없이 바로 쓰는 도구 (📈 학습 로그 진단 · ✂️ 자르기만)
    warn_chosen_off()
    run_control_ui.step_mode_toggle(team_id)  # 🔀 단계마다 확인 (기본 꺼짐)
    # ⚡ 빠른 답 (기본 꺼짐) — 업무 양식이 아닌 자유 질문이면 권유 한 줄 (모델로 판정하지 않음: 호출을 줄이려는 기능이라)
    quick_tip = ""
    if mode == FREE_FORM:
        quick_tip = ("💡 지금 질문은 짧아서 ⚡ 빠른 답을 권합니다 — 팀장 혼자 한 번에 답해 훨씬 빠릅니다."
                     if quick_hint(st.session_state.get("q_text", ""))
                     else "💡 한두 문장짜리 짧은 질문이면 ⚡ 빠른 답을 권합니다 — 팀장 혼자 한 번에 답해 훨씬 빠릅니다.")
    run_control_ui.quick_toggle(team_id, quick_tip)
    # (안쪽에 '원하는 최종 상태' 접기 상자가 있어 바깥은 접기 상자가 아닌 테두리 상자로 둔다 — Streamlit 은 접기 상자 중첩 불가)
    with st.container(border=True):
        task: TaskTemplate | None = next((t for t in team.tasks if t.id == mode), None)

        if task and is_concept:
            # ── 개념 편집 팀: ✍️ 작성(추가·수정 자동 판정) / 🗑 삭제 / 🎧 개념 듣기 (concept_ui.py) ──
            st.caption(task.description)
            if task.id == concept_ui.TASK_LISTEN:  # 카탈로그 개념·직접 적은 글 → 듣기용 MP3 (팀에 맡기지 않음, 버튼을 눌렀을 때만)
                concept_ui.catalog_listen(concept_ctx, team_id, RESULTS_DIR / team_id, models)  # 적은 글은 카탈로그 폴더 없이도 된다
            elif concept_ctx is None:
                st.warning("사이드바의 '📁 개념 카탈로그' 폴더를 먼저 맞춰 주세요.")
            else:
                request = concept_ui.input_form(concept_ctx, task.id, team_id, web_available, running,
                                                settings.get("concept", {}).get("related_limit", 6)) or {}
        elif task:
            # ── 팀 업무 양식: 입력칸 → 질문·최종 상태 브리프 자동 생성 (core/tasks.py) ──
            st.caption(task.description)
            with st.form(f"task_form_{team_id}_{task.id}", clear_on_submit=False):
                values = {}
                cols = st.columns(2)
                for i, field in enumerate(task.fields):
                    with cols[i % 2] if field.type not in ("textarea", "file") else st.container():
                        values[field.key] = render_field(field, key=f"tf_{team_id}_{task.id}_{field.key}")
                extra = st.text_area("추가 요청 (선택)", key=f"tf_{team_id}_{task.id}__extra", height=68,
                                     placeholder="예: 배당도 함께 고려해줘 / 아이가 걷기 힘들어해")
                use_web = st.checkbox("🌐 웹 검색 사용 (최신 뉴스·자료)", value=web_available, disabled=not web_available)
                submitted = st.form_submit_button("맡기기", type="primary")
            if submitted:
                try:
                    values = store_uploads(values, DATA_DIR / "uploads")  # 첨부 파일 → 저장 경로 (+ {key}_name)
                    if is_voice:
                        voice_ui.check_form(task.id, values, extra)
                    built = build_request(task, values, extra)
                except TaskInputError as e:
                    st.warning(str(e))
                else:
                    request = {
                        "question": built.question, "brief": built.brief, "auto_brief": False,
                        "use_web": bool(use_web and web_available), "tool_inputs": built.tool_inputs,
                        "extra_validators": built.validators, "harness_options": built.harness_options,
                    }
            if is_career:  # 그림·스캔 PDF → 비전 모델로 글자를 옮기고 사람이 확인한 뒤에 시작 (career_ui.py)
                request = career_ui.confirm_step(request, team_id, task.id, models,
                                                 [member_chains[n.id] for n in reversed(list(subtree(org, target).walk()))])
            if team.ask_first is not None:  # ❓ 질문 먼저 — 팀 설정이 있는 팀만 (없으면 지금처럼 바로 시작, ask_first_ui.py)
                request = ask_first_ui.step(request, team, task.id)
        else:
            # ── 자유 질문 (이 팀 분야만 — teams/<팀>/team.yaml 의 scope · free_examples, core/scope.py) ──
            examples = team.free_examples
            example_key = f"example_pick_{team_id}"

            def apply_example() -> None:
                """예시를 고르면 질문·최종 상태 입력란을 채운다 (selectbox 의 on_change 콜백)."""
                ex = next((e for e in examples if e.title == st.session_state[example_key]), None)
                if ex is None:
                    return
                st.session_state["q_text"] = ex.question
                st.session_state["b_goal"] = ex.goal
                st.session_state["b_criteria"] = "\n".join(ex.success_criteria)
                st.session_state["b_constraints"] = "\n".join(ex.constraints)
                st.session_state["b_format"] = ex.output_format

            if team.scope:
                scope_help = ("**다루는 것**\n" + "\n".join(f"- {x}" for x in team.scope.accepts)
                              + ("\n\n**다루지 않는 것**\n" + "\n".join(f"- {x}" for x in team.scope.rejects) if team.scope.rejects else ""))
                st.caption(f"🧭 이 팀이 다루는 질문: {team.scope.summary}"
                           + ("  \n(범용 창구 — 어떤 질문이든 받습니다)" if team.scope.accept_all
                              else "  \n다른 분야 질문은 맡기기 전에 알맞은 팀을 알려 드립니다."),
                           help=scope_help)
            c1, c2 = st.columns([1, 1])
            if examples:
                c1.selectbox("💡 질문 예시 (고르면 아래가 채워집니다)", ["(직접 입력)", *[e.title for e in examples]],
                             key=example_key, on_change=apply_example)
            with c2.popover("📝 좋은 질문 쓰는 법"):
                st.markdown(
                    """
    - ❌ 과정 지시: "1) HBF 검색하고 2) 정리한 다음 3) 표로 만들어줘"
    - ✅ 최종 상태: "**목표** 팀 회의에서 5분 안에 공유할 HBF 설명 자료 / **완료 기준** 정식 명칭·정의, HBM 과 비교 표, 사실마다 출처 / **제약** 비전공자용, A4 1장"
    - 과정(누가 무엇을 조사할지)은 supervisor 가 스스로 나눕니다. 사람은 **무엇이 되면 끝인지**만 정하면 됩니다.
    - 완료 기준은 검토자·비평가의 채점 기준이 됩니다 → 검증 가능한 문장으로 쓰세요.
    - 결과는 그대로 믿지 말고, 최종 결정 전에 검토·비평 기록을 확인하세요.
    """
                )
            attach_ui.show_carried(f"attach_drop_{team_id}")  # 📎 창구(접수·부서장)에서 넘어온 첨부
            with st.form("ask_form", clear_on_submit=False):
                question = st.text_area("질문", placeholder="무엇을 원하는지 한두 문장으로", height=90, key="q_text",
                                        help=f"이 팀이 다루는 질문: {team.scope.summary}" if team.scope else None)
                files = attach_ui.uploader("q_files")  # 📎 첨부 → 팀의 근거 자료 (core/tools/attachments.py)
                with st.expander("🎯 원하는 최종 상태 (선택 — 비워 두면 AI 가 질문에서 정리합니다)", expanded=False):
                    goal = st.text_input("최종 목표 — 결과물과 용도", key="b_goal", placeholder="예: 팀 회의에서 공유할 1장짜리 설명 자료")
                    criteria = st.text_area("완료 기준 — 한 줄에 하나", key="b_criteria", height=90,
                                            placeholder="예: 정식 명칭과 정의를 쓴다\n예: 사실마다 출처 번호를 단다")
                    constraints = st.text_area("제약 — 한 줄에 하나", key="b_constraints", height=68, placeholder="예: 비전공자용, A4 1장")
                    output_format = st.text_input("결과 형식", key="b_format", placeholder="예: 요약 → 비교 표 → 핵심 3개 → 출처")
                o1, o2 = st.columns(2)
                use_web = o1.checkbox("🌐 웹 검색 사용", value=web_available, disabled=not web_available)
                auto_brief = o2.checkbox("🤖 빈 항목은 AI 가 정리", value=True)
                submitted = st.form_submit_button("맡기기", type="primary")

            def lines(text: str) -> list[str]:
                return [x.strip() for x in text.splitlines() if x.strip()]

            block_key = f"scope_block_{team_id}"
            decision = None
            if submitted and not question.strip():
                st.warning("질문을 입력하세요.")
            elif submitted and attach_ui.blocked(files):
                pass  # 읽지 못하는 첨부 — 어느 파일이 왜 안 됐는지 알렸다 (맡기지 않음)
            elif submitted:
                st.session_state.pop(block_key, None)
                decision = check_scope(question.strip(), attach_ui.hint(files))
                if not decision["in_scope"]:
                    st.session_state[block_key] = {**decision, "question": question.strip()}
            render_scope_block(block_key)
            if submitted and question.strip() and decision and decision["in_scope"]:
                brief_input = DesiredState(
                    goal=goal.strip(), context="", success_criteria=lines(criteria), constraints=lines(constraints),
                    output_format=output_format.strip(), assumptions=[],
                )
                has_brief = not brief_input.is_empty() or brief_input.constraints or brief_input.output_format
                request = {
                    "question": question.strip(), "brief": brief_input if has_brief else None, "auto_brief": auto_brief,
                    "use_web": bool(use_web and web_available), "tool_inputs": attach_ui.collect(files, DATA_DIR),
                    "extra_validators": [], "harness_options": {},
                }
            # 📎 첨부에 그림·스캔 PDF 가 있으면 비전 모델로 글자를 옮기고 사람이 확인한 뒤 시작 (커리어부 확인 상자 재사용)
            request = attach_ui.vision_step(request, team_id, FREE_FORM, models, vision_chains())
            if is_career:  # 질문에 적은 GitHub·웹 주소 → 가져올 주소를 보여 주고 승인받은 뒤 읽는다 (career_ui.web_step)
                request = career_ui.web_step(request, team_id, FREE_FORM, models)
    return request


with st.sidebar:
    set_tab_title()

if st.session_state.get(HISTORY_KEY):
    history_dialog(st.session_state.pop(HISTORY_KEY))
# 👔 부서장 → 팀 — 부서장이 배정한 이유·모델 (없으면 지금 업무가 어느 팀 일인지 한 줄)
if not building_ui.assignment_banner(team_id, team.name, current) and current is not None:
    st.caption(f"👔 {dept_head.name} → **{team.name}** · {name_of(current['root_id'])}이(가) 맡은 업무")

# 일이 없을 때는 업무 입력칸을 맨 위에 — 질문하려고 조직도 아래까지 내려가지 않아도 된다
idle = current is None
if idle:
    request = render_task_input()

st.fragment(run_every=REFRESH_SEC if any_running else None)(live_area)()
# 끝난 업무 알림 (바로 위 watch_run_state 가 모아 둔 것 — 화면을 다시 그리지 않은 번에도 바로 뜨게 그 뒤에 둔다)
for done_id in st.session_state.pop(NOTICE_KEY, []):
    done_run = next((r for r in runs.values() if r["run_id"] == done_id), None)
    if done_run:
        where = team_names.get(done_run["team_id"], done_run["team_id"])
        if done_run.pop("notice", None) == "followup":
            st.toast(f"💬 {where} 추가 질문에 답이 왔습니다" + (" (오류 — 화면 확인)" if done_run.get("followup_error") else "")
                     + f": {short(run_title(done_run), 24)}", icon="💬")
        elif done_run["error"]:
            st.toast(f"⚠️ {where} 업무가 오류로 멈췄습니다: {short(run_title(done_run), 24)}", icon="⚠️")
        elif done_run["status"] == "step_check" and (done_run.get("checkpoint") or {}).get("point") == "assumptions":
            st.toast(f"🧭 {where} 업무가 시작 전 확인을 기다립니다 — 팀이 이해한 내용을 확인해 주세요: "
                     f"{short(run_title(done_run), 24)}", icon="🧭")
        elif done_run["status"] == "step_check":
            st.toast(f"🔀 {where} 업무가 단계 확인을 기다립니다 — 확인하고 '▶ 이대로 진행'을 눌러 주세요: "
                     f"{short(run_title(done_run), 24)}", icon="🔀")
        else:
            st.toast(f"🔔 {where} 업무가 끝났습니다 — 결과를 확인하고 결정해 주세요: {short(run_title(done_run), 24)}", icon="🔔")
render_member_models()
# 📜 팀원마다 실제로 받는 시스템 프롬프트 · 📚 교훈 관리 (prompt_ui.py) — 켰을 때만 그린다 (다시 그릴 때 드는 시간 없음)
if st.toggle(f"📜 {dept.name} 프롬프트·📚 교훈 보기", key=f"prompts_{dept_id}",
             help="부서장의 비평 관점, 팀원마다 다음 업무에서 받는 시스템 프롬프트(교훈 포함)를 보고 교훈을 고치거나 끕니다."):
    with st.container(border=True):
        prompt_ui.render_dept(dept, dept_head, DEPT_TEAMS, key=dept_id)


# ════════════════════════════════════════════════════════════════════
# 본문 ③ 최종 결과·결정 (작업이 끝난 뒤)
# ════════════════════════════════════════════════════════════════════
def launch(run: dict, events_factory) -> None:
    """워크플로우 이벤트를 백그라운드 스레드로 돌린다 — 새 업무·🔀 단계 확인 뒤 이어 가기·✏️ 고쳐 다시가 함께 쓴다."""
    features = set(team.features)  # 백그라운드 스레드에서 쓸 값은 미리 잡아 둔다
    design = design_ui.FEATURE in features
    run["post_busy"] = run.pop("post_busy_later", run["post_busy"])  # 단계 확인으로 미뤄 둔 후처리 표시를 되돌린다

    def on_finish(r: dict) -> None:
        paused = r["status"] == "step_check" or r.get("restarting")  # 아직 끝이 아님 — 후처리(지도·곡·도면)는 마지막에
        label = ""  # 후처리가 팀장 칸에 단 표시 — 끝날 때 이것만 지운다
        try:
            if r["status"] == "error":
                discard_run(r)  # 결정할 수 없는 실패 결과는 저장하지 않는다
                return
            storage.save_steps(r["run_id"], r["steps"], "reviewing" if paused else r["status"])
            if paused:
                return
            final = final_answer(r)
            if r["post_busy"] and final and design:
                # 설계 팀: 최종 레이아웃 JSON 으로 도면(+요청 시 3D) 그리기
                label = r["activity"][r["root_id"]] = "📐 도면 그리는 중"
                design_ui.post_process(r, final.content)
            elif r["post_busy"] and final and ROUTE_MAP in features:
                # 여행 팀: 최종 계획서로 경로 지도 만들기 (사람은 그동안 결과를 보고 결정할 수 있다)
                label = r["activity"][r["root_id"]] = "🗺 지도 만드는 중"
                try:
                    r["route"] = build_route(final.content, models, cache_path=DATA_DIR / "geocode_cache.json")
                except Exception as e:  # noqa: BLE001 — 지도 실패가 결과를 막지 않게
                    r["route_error"] = f"{type(e).__name__}: {e}"
            if r["post_busy"] and final and MUSIC_TRACK in features:
                # 음악 팀: 최종 답변의 가사·Lyria 블록으로 곡 만들기 (유료) → 길이 확인 → 듣고 채점 → 낮으면 다시
                label = r["activity"][r["root_id"]] = "🎵 곡 만드는 중 (Lyria)"
                try:
                    build_music(r, final.content)
                except Exception as e:  # noqa: BLE001 — 곡 생성 실패가 결과·결정을 막지 않게
                    r["music_error"] = f"{type(e).__name__}: {e}"
        finally:
            if r["status"] != "error":
                save_monitor(r)  # ⏱ 호출 기록 (멈출 때마다 덮어씀)
            end_activity(r, label)  # 지도·도면 만드는 중에 보낸 💬 추가 질문의 '답하는 중'은 남긴다
            if paused and r["post_busy"]:
                r["post_busy_later"] = True
            r["post_busy"] = False  # 화면 자동 갱신을 멈춰도 된다는 신호

    run["thread"] = start_run(run, events_factory, on_step=lambda r: storage.save_steps(r["run_id"], r["steps"], "reviewing"),
                              on_finish=on_finish)


def continue_step(run: dict, answer: dict) -> None:
    """🔀 단계 확인에서 고른 답으로 이어 간다 (같은 체크포인트 thread)."""
    prepare_resume(run)
    graph = make_graph()
    launch(run, lambda: resume_step(graph, org, answer, run["run_id"]))


def restart_run(run: dict, req: dict) -> str | None:
    """✏️ 질문·브리프 고쳐 다시 — 진행 중이면 멈추고, 지금 시도를 보관한 뒤 체크포인트에서 갈래를 만들어 다시. 실패 이유 또는 None."""
    rid = run["run_id"]
    if not run["done"]:
        run["restarting"] = True
        call_monitor.stop(rid, "✏️ 고쳐 다시 하려고 중단")
        thread = run.get("thread")
        if thread is not None:
            thread.join(30)
            if thread.is_alive():
                return "아직 멈추는 중입니다 — 잠시 뒤 다시 눌러 주세요."
    run["restarting"] = False
    what = []
    if req["question"] != run["question"]:
        what.append("질문 고침")
    if req["point"] == "plan" and run.get("brief") is not None and req["brief"] != run["brief"]:
        what.append("브리프 고침")
    why = f"{run_control_ui.RESTART_POINTS[req['point']]} · " + (", ".join(what) or "그대로 다시")
    # ⚡ 빠른 답 켜기·끄기 — '👥 팀 전체로 다시'는 끄고, 🔀 단계마다 확인을 고르면 팀 전체 방식으로 (빠른 답에는 멈출 단계가 없다)
    quick = req.get("quick", False if req["step_mode"] else None)
    if quick is False and run.get("quick"):
        why = "👥 팀 전체로 다시 (⚡ 빠른 답 → 팀 전체)" if req.get("quick") is False else why + " · 팀 전체로"
    archive_attempt(run, why)  # 💬 수정 대화도 이전 시도로 옮긴다 (옛 결과를 고친 수정본이 새 결과의 채택 후보로 남지 않게)
    storage.save_followups(rid, "")  # 실행 기록도 같은 상태로 — 다시 하는 도중에 앱을 꺼도 옛 수정본이 되살아나지 않는다
    call_monitor.new_round(rid)
    call_monitor.log(rid, "✏️ 고쳐 다시", why + (" · 🔀 단계마다 확인" if req["step_mode"] else ""))
    # 업무 분배부터면 고친 브리프가 곧 이번 브리프 (요청 정리를 다시 하지 않아 브리프 이벤트가 오지 않는다), 처음부터면 새로 정리될 때까지 비움
    run.update(question=req["question"], step_mode=req["step_mode"], brief=req["brief"] if req["point"] == "plan" else None,
               quick=run.get("quick", False) if quick is None else quick)
    prepare_resume(run, "✏️ 고쳐 다시")
    graph = make_graph()
    launch(run, lambda: restart_from(graph, org, rid, req["point"], req["question"], req["brief"], req["step_mode"], quick))
    return None


if current and (current["done"] or current["status"] == FOLLOWUP_RUNNING):
    if current["error"]:
        st.error(current["error"])
    elif current["status"] == "step_check":
        step_answer = run_control_ui.render_step_check(rc_ctx, current)  # 🔀 멈춘 곳 — 고르고 이어 가기
        if step_answer is not None:
            continue_step(current, step_answer)
            st.rerun()
    elif current["steps"]:
        if run_control_ui.render_quick_note(current):  # ⚡ 빠른 답 — 부서장 검토 없음 안내 · 👥 팀 전체로 다시
            # 같은 체크포인트에서 요청 정리부터 (같은 질문·브리프 입력·첨부·웹 설정) — 지금 답은 🆚 이전 시도로 남는다
            problem = restart_run(current, {"point": "brief", "question": current["question"], "brief": None,
                                            "step_mode": False, "quick": False})
            if problem:
                st.warning(problem)
            else:
                st.rerun()
        render_final_and_decision(current, run_key)

if (current and not current["error"] and current["status"] not in (*DECIDED, FOLLOWUP_RUNNING)
        and not current.get("restored")):
    final_now = current_result(current)[0] if current["done"] and current["status"] == "awaiting_human" else None
    run_control_ui.render_attempts(rc_ctx, current, final_now.content if final_now else None)  # 🆚 이전 시도와 비교
    restart_req = run_control_ui.render_restart(rc_ctx, current)  # ✏️ 질문·브리프 고쳐 다시
    if restart_req:
        problem = restart_run(current, restart_req)
        if problem:
            st.warning(problem)
        else:
            st.rerun()

if not idle:
    st.divider()
    request = render_task_input()


# ════════════════════════════════════════════════════════════════════
# 제출 → 백그라운드 실행 시작 (core/live.py)
# ════════════════════════════════════════════════════════════════════
# 👔 부서장이 배정하고 '▶ 바로 맡기기'를 누른 요청 (building_ui) · 🖥️ 커맨드 센터 터미널에서 맡긴 한 줄 (범위 확인을 거침)
# (부서장 배정 요청은 보통 render_task_input 이 먼저 꺼낸다 — 📎 첨부 그림 확인 단계 때문. 여기는 그 화면이 아닐 때의 대비)
request = request or take_assigned() or command_center_ui.pop_request(team_id, web_available)
if request:
    if running:
        st.warning("진행 중인 업무가 있습니다. 끝난 뒤에 새 업무를 맡겨 주세요.")
    else:
        # 같은 대상에 대한 직전 결과가 결정 없이 남아 있으면 → 피드백 없는 불필요 기록이므로 삭제
        if current and current["status"] not in DECIDED:
            discard_run(current)
        run = new_run(uuid.uuid4().hex, request["question"], target, team_id)
        run["trip_start"] = request["tool_inputs"].get("start_date")  # 지도 재생 시각용
        run["harness_options"] = request["harness_options"]  # 화면 검산표용 (주식 업무의 stock_checks 등)
        run["extra_validators"] = request["extra_validators"]  # 결정 전 수정본도 같은 검증기로 검사
        run["concept"] = request.get("concept")  # 개념 편집 팀: 자동 판정(추가/수정)·대상 항목
        # 지도 기능이 있는 팀은 처음부터 '후처리 예정'으로 표시 — 워크플로우가 끝난 뒤 지도까지 다 만들 때까지 화면이 자동 갱신된다
        features = set(team.features)
        design = design_ui.FEATURE in features
        run["post_busy"] = ROUTE_MAP in features or design or (MUSIC_TRACK in features and MUSIC_CFG["auto_generate"])
        run["design_opts"] = design_ui.options_from_inputs(request["tool_inputs"]) if design else None
        # 받을 형식·업무 종류 — 업무 양식일 때만 (자유 질문은 첨부만 있어도 예전처럼 '입력 없음'으로 본다)
        run["career_inputs"] = request["tool_inputs"] if career_ui.FEATURE in features and request["tool_inputs"].get("career_kind") else None
        run["edu_inputs"] = request["tool_inputs"] if education_ui.FEATURE in features else None  # 과목 id·업무 종류
        # 🔀 단계마다 확인 · ⏭ 다른 모델로 고를 때의 규칙(🆓 무료만·팀원 모델)은 맡기는 순간 값으로
        run["step_mode"] = bool(request.get("step_mode", st.session_state.get(run_control_ui.step_key(team_id))))
        run["quick"] = bool(request.get("quick", st.session_state.get(run_control_ui.quick_key(team_id))))  # ⚡ 빠른 답
        if run["quick"]:
            run["step_mode"] = False  # 빠른 답에는 멈출 단계가 없다
        run["free_only"] = bool(st.session_state.get("free_only"))
        run["member_choices"] = member_store.load(team_id, LEGACY_ID)
        given = request.get("brief")  # 📊 진행률: 요청 정리(브리프)를 AI 가 하는지 · 웹 검색을 하는지
        run["progress_hints"] = {
            "brief": bool(request.get("auto_brief", True))
            and not (given is not None and getattr(given, "goal", "").strip() and getattr(given, "success_criteria", None)),
            "web": bool(request.get("use_web")) and WEB_SEARCH_TOOL in team.tools,
        }
        runs[run_key] = run
        st.session_state[PENDING_FOCUS_KEY] = NO_FOCUS  # 새 업무는 조직도·질문만 보이는 상태로 시작 (에이전트를 누르면 펼침)
        storage.create_run(run["run_id"], team_id, target, run["question"])
        graph = make_graph()

        def events():
            return stream_office(
                graph, org, run["question"], target, thread_id=run["run_id"],
                use_web=request["use_web"], brief=request["brief"], auto_brief=request["auto_brief"],
                tool_inputs=request["tool_inputs"], extra_validators=request["extra_validators"],
                harness_options=request["harness_options"], step_mode=run["step_mode"], quick=run["quick"],
            )

        launch(run, events)
        if request["tool_inputs"].get(attach_ui.KEY):
            attach_ui.clear()  # 넘어온 첨부는 이 업무에 실었다 — 다음 질문에 따라가지 않게
        st.rerun()
