"""조직도(트리) 워크플로우 — LangGraph.

    START → brief → research → work → human_decision(interrupt) → feedback → END

  brief    : 질문을 '최종 상태 정의(Desired State)' 브리프로 정리 (core/brief.py) — 모든 에이전트가 이 브리프로 일한다
  research : 데이터 툴 + 웹 검색(선택)을 동시에 — 결과를 모든 에이전트 프롬프트에 근거 자료로 넣는다
  work     : 조직도 전체의 분배·초안·검토·통합 (서로 독립인 형제 서브트리는 동시에 진행)

🧭 가정 확인 (check_assumptions — 2026-11-16, 화면이 있는 실행만)
  요청 정리 모델이 '질문이 모호해 스스로 정한 가정'을 냈으면 brief 뒤에 한 번 멈춰 사람에게 1~3개 보여 준다
  ('모두 이대로 진행' 또는 고쳐 쓰기 → 고친 것은 브리프 제약 '사람이 정한 해석'). 질문 = 이미 나온 가정 (모델 호출 없음).
  묻지 않는 경우는 asks_assumptions — 🔀 단계마다 확인을 켜면 따로 멈추지 않고 ① 브리프 화면에서 함께 묻는다.

동작 (첨부 그림의 Multi-Agent Team 구조)
  👤 사용자 ↔ supervisor(클릭한 에이전트, 기본은 팀장)
  위 → 아래 : 관리자가 질문을 보고 필요한 하위 에이전트를 골라 업무를 나눠 준다          (plan)
  맨 아래   : 하위가 없는 실무자가 초안을 쓴다                                           (draft)
  아래 → 위 : 관리자가 하위 결과를 검토(1명) 또는 통합(여러 명)해 위로 올린다           (review / integrate)
  꼭대기    : supervisor 의 통합 결과가 최종 답변 → 사람이 채택/수정/반려 → 교훈 피드백

동시 진행 (work 노드 안의 스케줄러)
  할 일은 두 종류이고, 끝난 일이 다음 일을 열어 준다.
    visit(X)     : X 가 관리자면 업무 분배 → 맡은 하위들의 visit 을 '동시에' 시작 / 실무자면 초안 작성
    integrate(X) : X 가 맡긴 하위가 모두 끝나면 X 가 검토·통합 (그 전에는 절대 시작하지 않음)
  → 형제 서브트리는 서로 기다리지 않고, 한쪽이 먼저 끝나면 그쪽 상사의 통합이 바로 시작된다.
  스레드는 contextvars 를 복사하므로(ContextThreadPoolExecutor) emit()·토큰 스트리밍이 그대로 화면에 간다.
  단계(step)는 끝나는 즉시 화면으로 보내고(완료 순서), 그래프 상태의 steps 는 예전 순서(깊이 우선)로 정렬해 저장한다.
  LLM 동시 호출 수는 provider 별로 제한한다 (settings.yaml llm_concurrency → core/llm_factory.py).
  체크포인트는 work 노드가 끝날 때 남고, 사람 결정(interrupt) 직전 상태가 그대로 저장된다.

검증 (core/verification.py, core/harness)
  초안 → 하네스(결정론적 검증) 실패 시 에러 로그를 돌려주고 재작성 (Backtracking)
  검토·통합 → 비평가(Critic) 채점 → 불합격이면 자가 교정 → 하네스 검증

⚡ 빠른 답 (state["quick"], 기본 꺼짐 — 2026-11-16 '간단한 문의도 모델을 너무 많이 써서 오래 걸린다')
  팀장(문의 대상) 혼자 근거 자료(데이터 툴·첨부·웹)를 받아 한 번 답한다 → 하네스(final_only 포함)는 그대로, 실패하면 다시 쓰기.
  모델을 부르지 않는 것: 요청 정리(사용자가 채운 브리프만), 웹 검색어(질문을 그대로 검색), 분배·초안·검토, 부서장 비평, 🔀 단계 확인.
  결정 뒤 교훈: 고친 곳·코멘트가 없으면 규칙 교훈 + 문장 비교로 겹친 교훈 합치기 (모델 0번), 있으면 지금처럼 모델.
  '👥 팀 전체로 다시' = restart_from(point="brief", quick=False) — 같은 질문·입력으로 요청 정리부터 지금 방식.
"""

import operator
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, wait
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from core import call_monitor, dept_heads, harness, llm_factory, model_recs, search, step_mode, usage, verification
from core.agent import EDIT_RETRY_NOTE, OrgAgent, chunk_text, with_feedback
from core.llm_factory import NoAvailableModelError
from core.brief import DesiredState, draft_brief, empty_state
from core.config import load_skills, parent_map, subtree
from core.dept_heads import DeptHead
from core.feedback import (
    absorb_duplicates, active_lessons, generate_lessons, lesson_budget, propose_cleanup, rule_based_lessons, team_lessons,
)
from core.member_models import team_rank_models
from core.schemas import AgentAnswer, CleanupProposal, HumanDecision, Lesson, ModelsConfig, OrgNode, Rank, Team, ToolResult
from core.search import WebContext
from core.storage import Storage
from core.tools import run_tools
from core.tools.attachments import KEY as ATTACHMENTS, _label, files as attached_files

WEB_SEARCH_TOOL = "web_search"
DRAFT_TAG = "draft:"  # 초안 스트리밍 토큰에 붙이는 태그 접두어 (뒤에 에이전트 id)
QUICK_QUERY_CHARS = 120  # ⚡ 빠른 답의 웹 검색어 = 질문 앞부분 (검색어를 모델로 만들지 않는다)
QUICK_NOTE = ("[⚡ 빠른 답 — 혼자 최종 답변]\n팀원에게 나누지 않고 내가 바로 최종 답변을 쓴다. "
              "업무 브리프의 [최종 목표]·[완료 기준]·[결과 형식]을 모두 내가 맞춘다.")
QUICK_LOG = "⚡ 빠른 답 — 팀원 분배·검토 없이 팀장이 혼자 답함 (부서장 검토 없이 팀장이 바로 답했습니다)"


class OfficeState(TypedDict, total=False):
    """그래프가 단계마다 저장·전달하는 상태."""

    question: str  # 사용자가 입력한 원 질문
    root_id: str  # 이번 실행의 supervisor (클릭한 에이전트)
    brief_input: DesiredState | None  # 사용자가 화면에서 직접 채운 브리프 (일부만 채워도 됨)
    auto_brief: bool  # 빈 항목을 보조 모델이 채울지
    brief: DesiredState  # 완성된 브리프 → 에이전트들이 실제로 받는 업무 지시
    use_web: bool
    web: WebContext | None
    tool_inputs: dict  # 팀 업무 양식의 입력값 → 데이터 툴 입력 (예: stock, quantity, start_date)
    tool_results: list[ToolResult]  # 데이터 툴 결과 (주가·여행 달력 등)
    extra_validators: list[str]  # 업무 양식이 추가로 요구하는 하네스 검증기
    harness_options: dict  # 업무·툴이 정한 하네스 옵션 (예: required_terms, trip_days)
    tasks: dict[str, str]  # 에이전트 id → 맡은 업무 (위에서 내려온 지시)
    assigned: dict[str, list[str]]  # 관리자 id → 업무를 맡긴 하위 id 목록
    results: dict[str, AgentAnswer]  # 에이전트 id → 그 에이전트가 위로 올린 최종 결과
    steps: Annotated[list[AgentAnswer], operator.add]  # 타임라인 (모든 단계, 누적)
    decision: HumanDecision
    lessons: list[Lesson]
    merged: list[CleanupProposal]  # 새 교훈과 겹쳐 결정 직후 자동으로 합친 것 (merged_id = 합친 교훈, 되돌리기 가능)
    cleanup: list[CleanupProposal]  # 새 교훈과 충돌하는 옛 교훈 — 사용자가 고르기 전에는 안 바꿈
    notes: list[str]
    # 🔀 단계마다 확인 (core/step_mode.py) — 끄면(기본) 아래 값은 쓰지 않는다
    step_mode: bool
    directions: list[step_mode.DirectionOption]  # 팀장이 내놓은 진행 방향 (타입을 적어야 LangGraph 가 체크포인트 읽기 허용 목록에 넣는다)
    root_plan: dict | None  # 팀장의 업무 분배 {"chosen": [(하위 id, 업무)…]} — 사람이 확인·수정한 것
    quick: bool  # ⚡ 빠른 답 — 팀장 혼자 한 번 (맨 위 설명)


CHECKPOINT_TYPES: tuple[type, ...] = (
    DesiredState,
    WebContext,
    search.SearchResult,
    search.SourcePage,
    ToolResult,
    AgentAnswer,
    HumanDecision,
    Lesson,
    CleanupProposal,
    step_mode.DirectionOption,
)


def _checkpoint_allowlist() -> tuple[tuple[str, ...], ...]:
    """체크포인트(msgpack)에서 복원을 허용할 OfficeState·메시지 타입 목록 (그 밖의 임의 클래스는 차단)."""
    from langchain_core import messages as lc_messages

    allowed: set[tuple[str, ...]] = {(cls.__module__, cls.__name__) for cls in CHECKPOINT_TYPES}
    for name in (
        "BaseMessage", "BaseMessageChunk", "HumanMessage", "HumanMessageChunk", "AIMessage", "AIMessageChunk",
        "SystemMessage", "SystemMessageChunk", "ChatMessage", "ChatMessageChunk", "ToolMessage", "ToolMessageChunk",
        "FunctionMessage", "FunctionMessageChunk", "RemoveMessage",
    ):
        cls = getattr(lc_messages, name, None)
        if cls is not None:
            allowed.add((cls.__module__, cls.__name__))
    try:
        from langgraph.graph import _serde as lg_serde

        allowed |= lg_serde.build_serde_allowlist(schemas=[OfficeState])
    except Exception:  # noqa: BLE001 — 내부 헬퍼 경로가 바뀌어도 위의 명시 목록으로 동작한다
        pass
    return tuple(sorted(allowed))


CHECKPOINT_ALLOWLIST = _checkpoint_allowlist()


def _checkpoint_serde():
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWLIST)


def make_checkpointer(db_path):
    """사람 결정 대기 상태를 저장할 체크포인터. 서버를 재시작해도 이어서 진행할 수 있도록 SQLite 를 쓴다.

    OfficeState 에 쓰는 타입만 msgpack 허용 목록으로 고정해, 향후 LangGraph 엄격 모드(LANGGRAPH_STRICT_MSGPACK=true)에서도
    경고·차단 없이 읽히고 허용 목록 밖 임의 객체 역직렬화는 막는다.
    langgraph-checkpoint-sqlite 가 없으면 메모리 체크포인터로 대체 (서버 재시작 시 대기 상태 소실).
    """
    serde = _checkpoint_serde()
    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver(serde=serde)
    # Streamlit 은 매 실행을 다른 스레드에서 돌리므로 check_same_thread=False
    return SqliteSaver(sqlite3.connect(str(db_path), check_same_thread=False), serde=serde)


def cleanup_checkpoints(checkpointer, keep_thread_ids, min_vacuum_bytes: int = 1_048_576) -> dict:
    """결정이 끝났거나 runs.db 에 없는 고아 스레드의 체크포인트를 지우고, 빈 페이지가 쌓였으면 파일 용량을 회수한다."""
    keep = {str(tid) for tid in keep_thread_ids}
    conn = getattr(checkpointer, "conn", None)
    if conn is None:
        store = getattr(checkpointer, "storage", None)
        existing = set(store.keys()) if isinstance(store, dict) else set()
        stale = sorted(existing - keep)
        for tid in stale:
            if hasattr(checkpointer, "delete_thread"):
                checkpointer.delete_thread(tid)
        return {"deleted_threads": len(stale), "kept_threads": len(existing) - len(stale), "freed_bytes": 0, "vacuumed": False}

    if hasattr(checkpointer, "setup"):
        checkpointer.setup()
    lock = getattr(checkpointer, "lock", None)

    def _query_threads() -> set[str]:
        rows = conn.execute("SELECT DISTINCT thread_id FROM checkpoints UNION SELECT DISTINCT thread_id FROM writes").fetchall()
        return {str(r[0]) for r in rows}

    existing = _query_threads() if lock is None else _with_lock(lock, _query_threads)
    stale = sorted(existing - keep)
    for tid in stale:
        checkpointer.delete_thread(tid)

    def _maybe_vacuum() -> tuple[int, bool]:
        page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
        free_pages = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        free_bytes = page_size * free_pages
        should_vacuum = min_vacuum_bytes >= 0 and (
            (min_vacuum_bytes > 0 and free_bytes >= min_vacuum_bytes)
            or (min_vacuum_bytes == 0 and (bool(stale) or free_bytes > 0))
        )
        if not should_vacuum:
            return free_bytes, False
        if conn.in_transaction:
            conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return free_bytes, True

    free_bytes, vacuumed = _maybe_vacuum() if lock is None else _with_lock(lock, _maybe_vacuum)
    return {
        "deleted_threads": len(stale),
        "kept_threads": len(existing) - len(stale),
        "freed_bytes": free_bytes,
        "vacuumed": vacuumed,
    }


def _with_lock(lock, fn):
    with lock:
        return fn()


def build_office_graph(
    org: OrgNode,
    ranks: list[Rank],
    team: Team,
    models: ModelsConfig,
    settings: dict,
    verification_cfg: dict | None = None,
    storage: Storage | None = None,
    checkpointer=None,
    member_models: dict[str, str] | None = None,
    dept_head: DeptHead | None = None,
    head_choice: str = "",
):
    """조직도 전체로 그래프를 만든다. 어느 에이전트부터 시작할지는 실행할 때 root_id 로 정한다.

    member_models: 화면에서 고른 팀원별 모델 {에이전트 id: "provider:model"} (core/member_models.py).
    모델 후보는 여기서 한 번 정해 에이전트에 넣으므로, 실행 중에 선택을 바꿔도 이번 실행은 시작할 때의 모델 그대로다.
    dept_head / head_choice: 이 팀이 속한 부서의 부서장과 화면에서 고른 부서장 모델 — 비평가 (core/dept_heads.py).
    없으면 models.yaml critic → utility 로 비평한다 (비공개 팀은 팀장 모델).
    """
    verification_cfg = verification_cfg or {}
    lesson_chars = lesson_budget(settings)  # 에이전트마다 교훈 글자 한도 — 켜 둔 교훈은 이 안이면 모두 들어간다
    critic_cfg = verification.critic_settings(verification_cfg, team.verification)
    rubric = verification_cfg.get("review_rubric")
    with_human = checkpointer is not None  # interrupt 는 체크포인터가 있어야 동작한다
    if "llm_concurrency" in settings:
        llm_factory.set_concurrency(settings["llm_concurrency"])  # provider 별 동시 LLM 호출 수 (형제 동시 진행)

    ranks_by_id = {r.id: r for r in ranks}
    skills = load_skills(team.id)  # teams/<팀>/skills/*.md
    nodes = {n.id: n for n in org.walk()}
    names = {n.id: n.name or ranks_by_id[n.rank].name for n in nodes.values()}
    # 아무도 안 골랐으면 ⭐ 추천 → 직급 설정. 추천은 '지금 쓸 수 있는 첫 모델' 기준으로 상하 규칙을 맞춘다 (core/model_recs.py)
    status = llm_factory.provider_status(models) if model_recs.load().teams.get(team.id) else None
    chains = team_rank_models(org, models, team, member_models, status)
    agents = {
        n.id: OrgAgent(n, ranks_by_id[n.rank], team, models, rubric=rubric, names=names, skills=skills, chain=chains[n.id])
        for n in nodes.values()
    }
    parents = parent_map(org)
    critic_plan = dept_heads.critic_plan(models, team, chains, org.id, dept_head, head_choice)  # 비평가 = 부서장

    # ── 작은 도우미 ──────────────────────────────────────────────

    def lessons_for(node_id: str, question: str = "") -> list[str] | None:
        """프롬프트에 넣을 교훈 — 화면의 📜 프롬프트 보기(core/feedback.team_prompts)와 같은 함수로 고른다.
        question: 글자 한도를 넘을 때 이 질문과 관련 높은 세부 코멘트부터 넣는다 (규칙 문장은 모두 들어감)."""
        pick = team_lessons(storage, team.id, lesson_chars, question).get(node_id) if storage else None
        return pick.texts if pick else None

    source_readers = set((team.search.get("source_pages") or {}).get("for") or [])  # 읽은 원문을 받는 팀원 (core/search.read_sources)

    def evidence_parts(state: OfficeState, node_id: str | None = None) -> list[str]:
        """근거 자료 묶음 = 데이터 툴 결과(사실 수치)마다 1개 + 웹 검색 결과 1개 (+ source_readers 팀원에게는 읽은 원문 1개)."""
        parts = [f"## {t.title}\n{t.content}" for t in state.get("tool_results") or [] if t.content]
        web = state.get("web")
        if web and web.results:
            parts.append("## 🌐 웹 검색 결과\n" + web.as_prompt())
            if node_id in source_readers and web.pages_prompt():
                parts.append("## 📄 원문 발췌 (검색 결과 번호 그대로 인용)\n" + web.pages_prompt())
        return parts

    def web_text(state: OfficeState, node_id: str | None = None) -> str:
        """에이전트에게 줄 근거 자료 = 데이터 툴 결과(사실 수치) + 웹 검색 결과 (+ 읽은 원문 — source_readers 만)."""
        return "\n\n".join(evidence_parts(state, node_id))

    def emit(event: dict) -> None:
        """화면에 '누가 지금 무엇을 하는지' 알린다 (stream_mode='custom' 이벤트)."""
        get_stream_writer()(event)

    def harness_plan(state: OfficeState, node_id: str | None = None) -> tuple[list[str], dict]:
        """이번 실행에서 돌릴 검증기와 옵션 = 팀 기본 + 업무 양식 추가분 + 툴이 계산한 값.

        node_id 가 최종 답변자(root)가 아니면 final_only 검증기는 뺀다 (harness.also_at 에 적힌 에이전트는 예외).
        """
        validators = list(dict.fromkeys([*team.harness.validators, *(state.get("extra_validators") or [])]))
        if node_id is not None and node_id != state["root_id"]:
            also = team.harness.also_at
            validators = [v for v in validators if v not in team.harness.final_only or node_id in also.get(v, [])]
        options = {**team.harness.options, **(state.get("harness_options") or {})}
        for t in state.get("tool_results") or []:
            options = {**t.harness_options, **options}
        return validators, options

    def run_harness(answer: AgentAnswer, redo, state: OfficeState) -> AgentAnswer:
        """하네스 검증 → 실패하면 에러 로그를 돌려주고 다시 쓰게 한다 (최대 max_retries 회).

        redo(feedback, previous) 는 '피드백을 반영해 다시 작성'하는 함수 (초안/검토마다 다름).
        """
        cfg = team.harness
        validators, options = harness_plan(state, answer.node_id)
        if not validators:
            return answer
        log: list[str] = []
        results: list = []
        stuck = False
        for attempt in range(cfg.max_retries + 1):
            before, results = results, harness.run_validators(validators, answer.content, options)
            if harness.all_passed(results) or attempt == cfg.max_retries:
                break
            stuck = harness.same_failure(before, results)
            if stuck:  # 🔁 다시 써도 그대로면 남은 회차도 같을 가능성이 크다 → 모델 호출 아낌
                log.append(f"🔁 {harness.SAME_FAILURE_NOTE}")
                break
            if call_monitor.skipped("harness") or call_monitor.stopped():
                log.append("⛔ 사용자가 하네스 재시도를 건너뜀 → 지금 답변으로 진행")
                break
            feedback = harness.harness_feedback(results)
            log.append(f"하네스 실패 → 재작성 {attempt + 1}회: " + " / ".join(r.log for r in results if not r.passed))
            emit({"type": "retry", "node": answer.node_id, "reason": "harness"})
            previous = answer
            try:
                with call_monitor.purpose("harness"):
                    answer = redo(feedback, previous)
            except call_monitor.CallCancelled:
                # ⏱ 호출 모니터에서 건너뛰기·중단 → 끊긴 재작성은 버리고 직전 답변 유지
                answer = previous
                log.append("⛔ 하네스 재작성을 끊음 → 직전 답변 유지")
                break
            answer.attempts = previous.attempts + 1
            answer.verification_log = [*previous.verification_log, *answer.verification_log]
        answer.harness = results
        answer.verification_log = [*answer.verification_log, *log]
        if not harness.all_passed(results) and not stuck:
            answer.verification_log.append("하네스 재시도 한도 초과 — 검증 실패 상태로 진행")
        return answer

    def keep_best_attempt(tried: list[AgentAnswer], passed: bool) -> AgentAnswer:
        """자가 교정이 끝난 뒤 내보낼 답변. 마지막 교정본이 불합격이면 비평 점수가 가장 높은 답변을 유지한다.

        교정본이 원본보다 나빠질 수 있다 (실측: 개념 실행에서 4/5 → 교정 후 2/5 인데 2/5 가 나감).
        """
        last = tried[-1]
        if passed:
            if len(tried) > 1 and last.critic:
                last.verification_log.append(f"자가 교정 후 비평가 통과({last.critic.score}/5)")
            return last
        best = tried[verification.best_attempt([a.critic for a in tried])]
        scores = " → ".join(f"{a.critic.score}/5" if a.critic else "-" for a in tried)
        note = f"최종 비평가 여전히 불합격 (비평 점수 {scores})"
        if best is not last:
            note += f" → 교정본이 나아지지 않아 {tried.index(best) + 1}번째 답변을 유지"
        best.verification_log = [*last.verification_log, note]
        best.attempts = last.attempts
        return best

    # ── 노드 ────────────────────────────────────────────────────

    def brief_node(state: OfficeState) -> dict:
        """질문 → 최종 상태 정의(Desired State) 브리프.

        사용자가 목표와 완료 기준을 직접 채웠으면 그대로 쓰고(LLM 호출 없음),
        비었거나 일부만 채웠으면 보조 모델이 빈 항목을 채운다 (auto_brief=False 면 최소 브리프).
        """
        partial = state.get("brief_input") or empty_state()
        if partial.goal.strip() and partial.success_criteria:
            return {"brief": partial, "notes": []}
        if not state.get("auto_brief", True) or state.get("quick"):  # ⚡ 빠른 답은 요청 정리 모델을 부르지 않는다
            return {"brief": partial.model_copy(update={"goal": partial.goal or state["question"]}), "notes": []}
        emit({"type": "start", "node": state["root_id"], "kind": "brief"})
        try:
            # 웹 검색을 안 쓰는 업무면 '출처·최신 뉴스' 완료 기준을 넣지 않게 알린다 (research_node 와 같은 조건)
            # 📎 첨부는 이름만 알린다 — 모르면 '초안 미제공 → 플레이스홀더' 기준을 만든다 (내용은 research_node 가 근거 자료로)
            brief, notes = draft_brief(state["question"], models, partial,
                                       use_web=bool(state.get("use_web") and WEB_SEARCH_TOOL in team.tools),
                                       files=[_label(n) for _, n in attached_files(state.get("tool_inputs") or {})])
        except call_monitor.CallCancelled:  # ⏹ 중단 → 질문을 그대로 목표로
            return {"brief": partial.model_copy(update={"goal": partial.goal or state["question"]}),
                    "notes": ["⏹ 사용자가 중단 — 요청 정리 생략"]}
        return {"brief": brief, "notes": notes}

    def research_node(state: OfficeState) -> dict:
        """자료 조사 — 데이터 툴(주가·여행 달력 등)과 웹 검색(선택)을 동시에 돌린다 (서로 결과를 쓰지 않음)."""
        root = state["root_id"]
        brief = state["brief"]
        data_tools = [t for t in team.tools if t != WEB_SEARCH_TOOL]
        has_files = bool((state.get("tool_inputs") or {}).get(ATTACHMENTS))  # 📎 첨부 — 데이터 툴이 없는 팀도 읽는다

        def tools_job() -> list[ToolResult]:
            emit({"type": "start", "node": root, "kind": "tools"})
            return run_tools(data_tools, state["question"], state.get("tool_inputs") or {}, models)

        def web_job() -> WebContext:
            emit({"type": "start", "node": root, "kind": "research"})
            web_settings = {**settings, "web_search": {**settings.get("web_search", {}), **team.search}}
            if state.get("quick"):  # ⚡ 빠른 답 — 검색어를 모델로 만들지 않고 질문을 그대로 검색한다
                return search.search_queries([" ".join(state["question"].split())[:QUICK_QUERY_CHARS]], web_settings)
            # 검색어는 원 질문 + 목표로 만든다 (브리프 전체는 검색어 생성에 너무 길다). 팀별 검색 설정을 덮어쓴다
            return search.research(f"{state['question']}\n(목표: {brief.goal})", models, web_settings)

        use_web = bool(state.get("use_web") and WEB_SEARCH_TOOL in team.tools)

        def unless_stopped(future, empty):
            try:
                return future.result() if future else empty
            except call_monitor.CallCancelled:  # ⏹ 중단 → 조사 결과 없이
                return empty

        with ContextThreadPoolExecutor(max_workers=2) as pool:
            tools_f = pool.submit(tools_job) if (data_tools or has_files) and not call_monitor.stopped() else None
            web_f = pool.submit(web_job) if use_web and not call_monitor.stopped() else None
            tool_results = unless_stopped(tools_f, [])
            web = unless_stopped(web_f, None)
        return {
            "web": web,
            "tool_results": tool_results,
            "tasks": {root: brief.goal or state["question"]},  # supervisor 의 업무 = 최종 목표
            "assigned": {},
            "results": {},
        }

    # ── 할 일 하나씩 (스레드에서 실행 — 상태를 직접 바꾸지 않고 결과만 돌려준다) ──

    def plan_children(state: OfficeState, node_id: str, task: str, lessons) -> tuple[list[tuple[str, str]], AgentAnswer | None]:
        """위 → 아래: 업무 분배. 돌려주는 값 = ([(하위 id, 업무)…], 분배 단계 또는 None)."""
        node, agent = nodes[node_id], agents[node_id]
        if len(node.children) == 1:
            # 하위가 한 명이면 LLM 을 부르지 않고 업무를 그대로 넘긴다 (비용 절약)
            return [(node.children[0].id, task)], None
        emit({"type": "start", "node": node_id, "kind": "plan"})
        plan = agent.plan(state["brief"].as_prompt(state["question"]), task, web_text(state, node_id), lessons)
        valid = {c.id for c in node.children}
        chosen, seen = [], set()
        for a in plan.delegation.assignments:
            if a.child_id in valid and a.child_id not in seen:
                chosen.append((a.child_id, a.subtask))
                seen.add(a.child_id)
        if not chosen:  # 잘못된 id 만 골랐으면 전원에게 같은 업무
            chosen = [(c.id, task) for c in node.children]
        return chosen, plan

    def draft(state: OfficeState, node_id: str, task: str, lessons, quick: bool = False) -> AgentAnswer:
        """맨 아래: 실무자 초안 (+ 하네스). quick = ⚡ 빠른 답 — 팀장이 혼자 최종 답변을 쓴다 (task 는 비움)."""
        agent = agents[node_id]
        emit({"type": "start", "node": node_id, "kind": "draft"})
        # 맡은 업무가 최종 답변자의 업무(= 최종 목표)와 다르면 상사가 나눠 준 것 — '[완료 기준]은 팀 전체 기준'이라고 알린다
        split = not quick and task != state["tasks"].get(state["root_id"])
        messages = agent.draft_messages(state["brief"].as_prompt(state["question"]), task, web_text(state, node_id), lessons, split)
        if quick:
            messages = [*messages[:-1], HumanMessage(f"{messages[-1].content}\n\n{QUICK_NOTE}")]
        tag = DRAFT_TAG + node_id

        def restart() -> None:
            # 모델이 쓰는 도중 끊겨 처음부터 다시 쓸 때 — 화면의 '작성 중' 미리보기를 비운다
            emit({"type": "retry", "node": node_id, "reason": "model"})

        try:
            answer = agent.draft(messages, tag, restart)

            def redo_draft(feedback: str, previous: AgentAnswer) -> AgentAnswer:
                return agent.draft(with_feedback(messages, previous.content, feedback), tag, restart)

            return run_harness(answer, redo_draft, state)
        except NoAvailableModelError as e:
            if quick:
                raise  # 팀장 혼자 답하는데 모델이 모두 실패 — 다른 결과로 보완할 수 없으므로 오류로 멈춘다
            # 실무자 한 명의 모든 모델이 실패해도 팀 전체를 멈추지 않는다 → 실패 표시를 남기고 관리자가 나머지로 진행
            lines = str(e).splitlines()
            # 호출 전에 막힌 경우(무료 서버 꺼짐·키 없음)는 그 이유 한 줄뿐 → 본문에도 이유를 쓴다
            reason = "" if len(lines) > 1 else f" ({lines[0].split(': ', 1)[-1]})" if lines else ""
            return AgentAnswer(
                node_id=node_id, rank_id=agent.rank.id, kind="draft",
                content=f"⚠️ {agent.name}: 모델 오류로 초안을 작성하지 못했습니다{reason}. 이 부분은 다른 결과로 보완해야 합니다.",
                model=agent.rank_models.primary, errors=lines[1:][:6] or lines[:1],
                verification_log=["모든 후보 모델 호출 실패 → 이 에이전트 없이 진행"],
            )

    def integrate(state: OfficeState, node_id: str, task: str, children: list[AgentAnswer], lessons) -> AgentAnswer:
        """아래 → 위: 검토(1명) / 통합(여러 명) (+ 비평가·자가 교정 + 하네스)."""
        agent = agents[node_id]
        brief: DesiredState = state["brief"]
        question, web = brief.as_prompt(state["question"]), web_text(state, node_id)
        kind = "integrate" if len(children) > 1 else "review"
        emit({"type": "start", "node": node_id, "kind": kind})
        messages = agent.review_messages(question, task, children, web, lessons)
        answer = agent.review(messages, children)

        def again(feedback: str, previous: AgentAnswer) -> AgentAnswer:
            # 고칠 곳(edits) 방식이면 모델이 마지막으로 본 글(직전 결과)에 적용한다
            base = previous.content if agent.edit_mode else None
            if agent.edit_mode and len(children) == 1:  # edits 로 고치는 회차 (agent.review 와 같은 조건)
                feedback = f"{feedback}\n{EDIT_RETRY_NOTE}"  # 앞서 낸 edits 는 이미 반영됐다 — 지금 글 기준으로 새로 고칠 곳만
            return agent.review(with_feedback(messages, previous.review.model_dump_json(), feedback), children, base)

        # 비평가(Critic): 검토 과정의 논리 비약을 채점 → 불합격이면 자가 교정
        use_critic = critic_cfg["enabled"] and (critic_cfg["scope"] == "all" or node_id == state["root_id"])
        if use_critic:
            # 입력이 너무 크면 비평이 느리고 멈춘다 (2026-11-04 실측: 팀장 통합본 4만 토큰) → 하위 결과를 몫대로 줄인다
            reviewed_input = verification.trim_reviewed([c.content for c in children], critic_cfg["input_chars"])
            # 비평가도 근거 자료를 봐야 '숫자에는 출처·기준일' 같은 규칙을 실제로 대조할 수 있다 (길이는 예산 안으로)
            evidence = verification.trim_evidence(evidence_parts(state), critic_cfg["evidence_chars"])
            answer.verification_log = [*answer.verification_log, *(f"⚠️ {w}" for w in critic_plan.warnings)]
            tried: list[AgentAnswer] = []  # 비평을 받은 답변들 (원본 → 교정본 순)
            passed, user_skip = True, False
            for round_ in range(critic_cfg["max_self_corrections"] + 1):
                if call_monitor.skipped("critic") or call_monitor.stopped():
                    answer.verification_log.append("⛔ 사용자가 비평을 건너뜀 → 지금 답변으로 진행")
                    user_skip = True
                    break
                emit({"type": "start", "node": node_id, "kind": "critic"})
                try:
                    with call_monitor.purpose("critic"):
                        done = verification.critique(
                            # 채점 기준 = 팀 검토 기준 + 브리프의 완료 기준
                            question, reviewed_input, answer.review, [*team.review_criteria, *brief.success_criteria], models,
                            critic_cfg.get("rules"), evidence, chain=critic_plan.chain,
                            persona=dept_head.critic_persona() if dept_head else "", who=f"{critic_plan.who} (비평가)",
                            answer_chars=critic_cfg["answer_chars"],
                        )
                except call_monitor.CallCancelled:
                    answer.verification_log.append("⛔ 사용자가 비평을 끊음 → 지금 답변으로 진행")
                    user_skip = True
                    break
                critic = done.critic
                answer.critic, answer.critic_model, answer.critic_by = critic, done.spec, critic_plan.who
                answer.verification_log += done.errors
                if done.is_fallback and done.spec:
                    answer.verification_log.append(f"비평가 대안 모델 {done.spec.label} 로 비평")
                tried.append(answer)
                passed = verification.critic_passed(critic, critic_cfg["min_score"])
                if passed or round_ == critic_cfg["max_self_corrections"]:
                    break
                emit({"type": "retry", "node": node_id, "reason": "critic"})
                previous = answer
                try:
                    with call_monitor.purpose("self_correct"):
                        answer = again(verification.correction_message(critic), previous)
                except call_monitor.CallCancelled:
                    answer = previous
                    answer.verification_log.append("⛔ 사용자가 자가 교정을 끊음 → 직전 답변 유지")
                    user_skip = True
                    break
                answer.attempts = previous.attempts + 1
                answer.verification_log = [
                    *previous.verification_log,
                    f"비평가 불합격({critic.score}/5) → 자가 교정 {round_ + 1}회",
                    *answer.verification_log,
                ]
            if tried and not user_skip:
                answer = keep_best_attempt(tried, passed)

        return run_harness(answer, again, state)

    # ── 스케줄러 ────────────────────────────────────────────────

    def partial_answer(node_id: str, assigned: dict, results: dict) -> AgentAnswer:
        """⏹ 중단 — node_id 의 결과가 없으면 그 아래에서 끝난 결과(가장 위쪽)를 모아 부분 결과로 만든다."""
        def collect(nid: str) -> list[AgentAnswer]:
            if nid in results:
                return [results[nid]]
            return [a for cid in assigned.get(nid, []) for a in collect(cid)]

        parts = collect(node_id)
        agent = agents[node_id]
        body = "\n\n".join(f"### {names.get(a.node_id, a.node_id)}\n{a.content}" for a in parts)
        return AgentAnswer(
            node_id=node_id, rank_id=agent.rank.id, kind="integrate",
            content=body or "⏹ 중단됨 — 아직 완성된 결과가 없습니다.",
            model=agent.rank_models.primary,
            verification_log=[f"⏹ 사용자가 중단 — 지금까지 끝난 결과 {len(parts)}개를 모은 부분 결과 (검토·통합 안 함)"],
        )

    def run_work(state: OfficeState, phase: str) -> dict:
        """조직도 전체를 처리한다. 서로 기다릴 필요가 없는 일(형제 서브트리)은 스레드로 동시에 진행한다.

        상태(tasks·assigned·results)는 이 함수(메인 스레드)만 바꾼다 → 스레드끼리 경쟁하지 않는다.
        한 에이전트에서 예외가 나면 새 일은 더 시작하지 않고, 이미 진행 중인 일이 끝난 뒤 그 예외를 그대로 올린다.

        phase (🔀 단계마다 확인일 때만 나뉜다)
          all       : 분배·초안·검토·통합을 한 번에 (기본)
          visit     : 분배·초안까지만 — 통합은 사람이 초안을 확인한 뒤로 미룬다
          integrate : 미뤄 둔 통합만 (아래부터)
        ⏹ 중단(⏱ 호출 모니터)되면 새 일을 시작하지 않고, 끝난 결과를 모아 supervisor 의 부분 결과로 마무리한다.
        """
        root = state["root_id"]
        tasks = dict(state["tasks"])
        assigned = dict(state.get("assigned") or {}) if phase == "integrate" else {}
        results = dict(state.get("results") or {}) if phase == "integrate" else {}
        plans: dict[str, AgentAnswer] = {}
        fresh: set[int] = set()  # 이번 호출에서 새로 나온 단계 (id) — 상태의 steps 에는 이것만 더한다
        running: dict[Future, tuple[str, str]] = {}  # future → (op, 에이전트 id)
        failures: list[BaseException] = []

        def as_agent(job, node_id: str):
            """스레드 안의 모델 호출 기록에 에이전트 id 를 붙인다 (화면 '🎛 팀원 모델 선택'의 팀원별 사용량)."""
            def run(*args):
                with usage.scope(agent_id=node_id):
                    return job(*args)

            return run

        with ContextThreadPoolExecutor(max_workers=len(subtree(org, root).walk())) as pool:

            def start(op: str, node_id: str) -> None:
                if failures or call_monitor.stopped():
                    return  # 이미 실패했거나 사람이 중단한 실행 — 새 일은 시작하지 않는다
                if op == "integrate" and phase == "visit":
                    return  # 통합은 사람이 초안을 확인한 뒤 (check_drafts → integrate 노드)
                lessons = lessons_for(node_id, state["question"])  # 저장소 조회는 메인 스레드에서
                if op == "integrate":
                    children = [results[cid] for cid in assigned[node_id]]
                    future = pool.submit(as_agent(integrate, node_id), state, node_id, tasks[node_id], children, lessons)
                elif nodes[node_id].children:
                    future = pool.submit(as_agent(plan_children, node_id), state, node_id, tasks[node_id], lessons)
                else:
                    future = pool.submit(as_agent(draft, node_id), state, node_id, tasks[node_id], lessons)
                running[future] = (op, node_id)

            def delegate(node_id: str, chosen: list[tuple[str, str]], plan: AgentAnswer | None) -> None:
                assigned[node_id] = [cid for cid, _ in chosen]
                for cid, subtask in chosen:
                    tasks[cid] = subtask
                # 화면: 관리자는 '하위 결과 대기', 업무를 받은 하위는 '대기' 로 표시
                emit({"type": "delegated", "node": node_id, "children": assigned[node_id]})
                if plan is not None:
                    plans[node_id] = plan
                    fresh.add(id(plan))
                    emit({"type": "step", "step": plan})
                for cid in assigned[node_id]:
                    start("visit", cid)  # 형제들을 한꺼번에 시작 → 동시에 진행

            def finished(node_id: str, outcome: AgentAnswer) -> None:
                # 결과 확정 → 화면에 바로 알리고, 형제가 모두 끝났으면 상사의 통합을 시작한다
                results[node_id] = outcome
                fresh.add(id(outcome))
                emit({"type": "step", "step": outcome})
                parent = parents.get(node_id)
                if node_id != root and parent in assigned and all(cid in results for cid in assigned[parent]):
                    start("integrate", parent)

            if phase == "integrate":
                # 미뤄 둔 통합 — 하위가 모두 끝난 관리자부터 (그 위는 아래 통합이 끝나면 차례로 열린다)
                for node_id in [n for n, kids in assigned.items() if n not in results and all(c in results for c in kids)]:
                    start("integrate", node_id)
            elif state.get("root_plan") and nodes[root].children:
                delegate(root, [tuple(x) for x in state["root_plan"]["chosen"]], None)  # 팀장 분배는 lead_plan 노드에서 끝남
            else:
                start("visit", root)
            while running:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda f: running[f][1]):  # 같은 순간에 끝난 일은 id 순으로
                    op, node_id = running.pop(future)
                    try:
                        outcome = future.result()
                    except call_monitor.CallCancelled:
                        if not call_monitor.stopped():
                            raise
                        continue  # ⏹ 중단으로 끊긴 일 — 끝난 결과만으로 마무리한다
                    except Exception as e:  # noqa: BLE001 — 진행 중인 형제들이 끝날 때까지 기다렸다가 다시 올린다
                        failures.append(e)
                        continue
                    if op == "visit" and nodes[node_id].children:
                        delegate(node_id, *outcome)
                        continue
                    finished(node_id, outcome)
        if failures:
            raise failures[0]
        if call_monitor.stopped() and root not in results:
            results[root] = partial_answer(root, assigned, results)
            fresh.add(id(results[root]))
            emit({"type": "step", "step": results[root]})

        def in_order(node_id: str) -> list[AgentAnswer]:
            # 그래프 상태에는 한 명씩 처리하던 때와 같은 깊이 우선 순서로 남긴다 → 실행마다 같은 순서
            steps = [plans[node_id]] if node_id in plans else []
            for cid in assigned.get(node_id, []):
                steps += in_order(cid)
            return steps + ([results[node_id]] if node_id in results else [])

        steps = [s for s in in_order(root) if id(s) in fresh]
        return {"tasks": tasks, "assigned": assigned, "results": results, "steps": steps}

    def quick_work(state: OfficeState) -> dict:
        """⚡ 빠른 답 — 팀장(문의 대상) 혼자 한 번 쓰고 하네스만. 분배·검토·비평 없음."""
        root = state["root_id"]
        answer = None
        if not call_monitor.stopped():
            try:
                with usage.scope(agent_id=root):
                    answer = draft(state, root, "", lessons_for(root, state["question"]), quick=True)
            except call_monitor.CallCancelled:
                if not call_monitor.stopped():
                    raise
        if answer is None:  # ⏹ 중단
            answer = partial_answer(root, {}, {})
        else:
            answer.verification_log = [*answer.verification_log, QUICK_LOG]
        emit({"type": "step", "step": answer})
        return {"assigned": {}, "results": {root: answer}, "steps": [answer]}

    def work_node(state: OfficeState) -> dict:
        if state.get("quick"):
            return quick_work(state)
        return run_work(state, "all")

    # ── 🔀 단계마다 확인 (state["step_mode"] 일 때만 지나가는 노드) ──────────
    # 멈추는 노드(check_*)에는 LLM 호출이 없다 — interrupt 뒤 재개하면 그 노드를 처음부터 다시 실행하기 때문.

    def run_id_of(config: RunnableConfig) -> str:
        return (config or {}).get("configurable", {}).get("thread_id") or ""

    def propose_node(state: OfficeState) -> dict:
        """팀장이 서로 다른 진행 방향 2~3개를 제안한다 (사람이 ① 에서 고름)."""
        root = state["root_id"]
        if call_monitor.stopped():
            return {"directions": []}
        agent = agents[root]
        emit({"type": "start", "node": root, "kind": "plan"})
        try:
            with usage.scope(agent_id=root), call_monitor.purpose("directions"):
                call = llm_factory.invoke_structured(
                    agent.rank_models, models, step_mode.DirectionOptions,
                    step_mode.direction_messages(agent.system_prompt(lessons_for(root, state["question"])), state["brief"].as_prompt(state["question"])),
                    agent.name,
                )
            return {"directions": call.parsed.options[:3]}
        except (NoAvailableModelError, call_monitor.CallCancelled) as e:
            return {"directions": [], "notes": [f"방향 제안 생략: {str(e).splitlines()[0][:200]}"]}

    def check_brief_node(state: OfficeState, config: RunnableConfig) -> dict:
        if call_monitor.stopped():
            return {}
        answer = interrupt(step_mode.brief_payload(state["brief"], state.get("directions") or [], state["root_id"]))
        brief, note = step_mode.apply_brief(state["brief"], answer)
        call_monitor.log(run_id_of(config), "🔀 " + step_mode.POINTS["brief"], note)
        return {"brief": brief, "tasks": {state["root_id"]: brief.goal or state["question"]}}

    def asks_assumptions(state: OfficeState) -> bool:
        """🧭 가정 확인으로 멈출지 — 코드가 센 값(새 가정 개수)만 본다. '모호도 점수'를 모델에게 매기게 하지 않는다.

        묻지 않음: 화면 없이 도는 실행(체크포인터 없음 — 평가·자율 실행), ⚡ 빠른 답(요청 정리 모델을 부르지 않음),
        🔀 단계마다 확인(① 화면에서 함께 물음), 사람이 목표·완료 기준을 다 채움(업무 양식도 — 모델이 가정하지 않음), 새 가정 0개.
        """
        return bool(with_human and not state.get("quick") and not state.get("step_mode")
                    and step_mode.new_assumptions(state["brief"], state.get("brief_input")))

    def check_assumptions_node(state: OfficeState, config: RunnableConfig) -> dict:
        if call_monitor.stopped():
            return {}
        pending = step_mode.new_assumptions(state["brief"], state.get("brief_input"))
        answer = interrupt(step_mode.assumptions_payload(pending, state["root_id"]))
        brief, note = step_mode.apply_assumptions(state["brief"], answer)
        call_monitor.log(run_id_of(config), step_mode.POINTS["assumptions"], note)
        return {"brief": brief} if brief is not state["brief"] else {}

    def lead_plan_node(state: OfficeState) -> dict:
        """팀장의 업무 분배만 먼저 (사람이 ② 에서 확인). 하위가 없으면 할 일 없음."""
        root = state["root_id"]
        if not nodes[root].children or call_monitor.stopped():
            return {"root_plan": None}
        try:
            with usage.scope(agent_id=root):
                chosen, plan = plan_children(state, root, state["tasks"][root], lessons_for(root, state["question"]))
        except call_monitor.CallCancelled:
            return {"root_plan": None}
        if plan is not None:
            emit({"type": "step", "step": plan})
        return {"root_plan": {"chosen": chosen}, "steps": [plan] if plan is not None else []}

    def check_plan_node(state: OfficeState, config: RunnableConfig) -> dict:
        root, plan = state["root_id"], state.get("root_plan")
        if not plan or call_monitor.stopped():
            return {}
        chosen = [tuple(x) for x in plan["chosen"]]
        last_plan = next((s for s in reversed(state.get("steps") or []) if s.kind == "plan" and s.node_id == root), None)
        answer = interrupt(step_mode.plan_payload(root, chosen, last_plan, [c.id for c in nodes[root].children]))
        new, note = step_mode.apply_plan(chosen, answer, {c.id for c in nodes[root].children})
        call_monitor.log(run_id_of(config), "🔀 " + step_mode.POINTS["plan"], note)
        return {"root_plan": {"chosen": new}}

    def visit_node(state: OfficeState) -> dict:
        return run_work(state, "visit")

    def check_drafts_node(state: OfficeState, config: RunnableConfig) -> dict:
        results = state.get("results") or {}
        if call_monitor.stopped() or state["root_id"] in results:
            return {}
        leaves = [n.id for n in subtree(org, state["root_id"]).walk() if not n.children]
        answer = interrupt(step_mode.drafts_payload(state["root_id"], results, leaves))
        new_results, instruction, note = step_mode.apply_drafts(results, answer)
        call_monitor.log(run_id_of(config), "🔀 " + step_mode.POINTS["drafts"], note)
        update: dict = {"results": new_results}
        if instruction:  # 통합하는 관리자들이 모두 보도록 브리프의 제약에 넣는다
            brief = state["brief"]
            update["brief"] = brief.model_copy(update={"constraints": [*brief.constraints, f"통합 지시(사용자): {instruction}"]})
        return update

    def integrate_node(state: OfficeState) -> dict:
        return run_work(state, "integrate")

    def human_decision_node(state: OfficeState) -> dict:
        # 여기서 그래프가 멈추고, UI 가 Command(resume=HumanDecision 값)으로 재개한다
        value = interrupt({"type": "human_decision", "root": state["root_id"]})
        return {"decision": HumanDecision.model_validate(value)}

    def _has_external_input(state: OfficeState) -> bool:
        """웹 검색·원문 크롤링·첨부 파일·외부 주소를 읽은 실행인가 (OWASP AIVSS CP:C 교훈 영속성 오염 방지용)."""
        web = state.get("web")
        if web and (web.results or web.pages):
            return True
        inputs = state.get("tool_inputs") or {}
        return bool(attached_files(inputs) or inputs.get("web_results") or inputs.get("fetched"))

    def feedback_node(state: OfficeState, config: RunnableConfig) -> dict:
        decision: HumanDecision = state["decision"]
        # ⚡ 빠른 답을 고친 곳·코멘트 없이 결정했으면 교훈 모델이 더할 정보가 없다 (참여자 = 팀장 1명, 사람 지적 없음)
        #   → 규칙 교훈('채택됨 — 유지' / '반려됨 — 의도 확인')과 문장 비교만으로 겹친 교훈 합치기. 모델 0번
        plain = bool(state.get("quick")) and not decision.edited and not decision.comment.strip()
        if plain:
            lessons, notes = rule_based_lessons(state["steps"], decision, names, parents), []
        else:
            lessons, notes = generate_lessons(state["question"], state["steps"], decision, names, parents, team, models)
        merged, cleanup = [], []
        if storage:
            run_id = config.get("configurable", {}).get("thread_id")
            quarantined = not plain and _has_external_input(state)
            new_ids = dict(zip((l.agent_id for l in lessons),
                               storage.add_lessons(team.id, run_id, lessons, active=not quarantined)))
            if quarantined:
                notes = [*notes, "🔒 외부 자료(웹 검색·첨부·외부 주소)를 읽은 업무의 새 교훈은 확인 전까지 꺼 둔 채로 저장했습니다."]
            else:
                # 새 교훈과 겹치거나 충돌하는 옛 교훈을 찾는다 — 겹치면 바로 합쳐 '피드백 N회 반복'으로 강조(원래 교훈은 끔),
                # 충돌은 어느 쪽이 맞는지 사람만 알므로 바꾸지 않고 화면에서 고르게 한다
                proposals, more = propose_cleanup(team, active_lessons(storage, team.id), names, models, new_ids, use_model=not plain)
                merged, cleanup = absorb_duplicates(storage, proposals)
                notes = [*notes, *more]
        return {"lessons": lessons, "merged": merged, "cleanup": cleanup, "notes": notes}

    def stepwise(state: OfficeState) -> bool:
        return bool(with_human and state.get("step_mode") and not state.get("quick"))  # ⚡ 빠른 답은 멈출 단계가 없다

    after_work = "human_decision" if with_human else END
    graph = StateGraph(OfficeState)
    graph.add_node("brief", brief_node)
    graph.add_node("research", research_node)
    graph.add_node("work", work_node)
    graph.add_edge(START, "brief")
    if with_human:
        # 🔀 단계마다 확인 — 켰을 때만 옆길로 간다 (끄면 brief → research → work → human_decision 그대로)
        graph.add_node("check_assumptions", check_assumptions_node)
        graph.add_node("propose", propose_node)
        graph.add_node("check_brief", check_brief_node)
        graph.add_node("lead_plan", lead_plan_node)
        graph.add_node("check_plan", check_plan_node)
        graph.add_node("visit", visit_node)
        graph.add_node("check_drafts", check_drafts_node)
        graph.add_node("integrate", integrate_node)
        graph.add_conditional_edges(
            "brief", lambda s: "propose" if stepwise(s) else "check_assumptions" if asks_assumptions(s) else "research",
            ["propose", "check_assumptions", "research"],
        )
        graph.add_edge("check_assumptions", "research")
        graph.add_edge("propose", "check_brief")
        graph.add_edge("check_brief", "research")
        graph.add_conditional_edges("research", lambda s: "lead_plan" if stepwise(s) else "work", ["lead_plan", "work"])
        graph.add_edge("lead_plan", "check_plan")
        graph.add_edge("check_plan", "visit")
        graph.add_edge("visit", "check_drafts")
        graph.add_conditional_edges(
            "check_drafts", lambda s: "human_decision" if s["root_id"] in (s.get("results") or {}) else "integrate",
            ["human_decision", "integrate"],
        )
        graph.add_edge("integrate", "human_decision")
        graph.add_node("human_decision", human_decision_node)
        graph.add_node("feedback", feedback_node)
        graph.add_edge("work", after_work)
        graph.add_edge("human_decision", "feedback")
        graph.add_edge("feedback", END)
    else:
        graph.add_edge("brief", "research")
        graph.add_edge("research", "work")
        graph.add_edge("work", after_work)
    return graph.compile(checkpointer=checkpointer)


# ─── 실행·이벤트 변환 (UI 가 쓰는 함수) ─────────────────────────────


def _config(org: OrgNode, thread_id: str | None) -> dict:
    # 단계 수 상한 (brief → research → work → human_decision → feedback). work 는 노드 하나 안에서 조직도 전체를 처리한다
    config = {"recursion_limit": 25}
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}
    return config


def _events(graph, inputs, config) -> Iterator[tuple[str, object]]:
    """LangGraph 스트림을 화면에서 쓰기 쉬운 이벤트로 바꾼다."""
    for mode, data in graph.stream(inputs, config, stream_mode=["custom", "messages", "updates"]):
        if mode == "custom":  # emit() 으로 보낸 '시작/재시도/완료' 알림
            # 단계 완료는 끝나는 즉시(완료 순서) 알린다 — 형제들이 동시에 일하므로 work 노드 전체가 끝날 때까지 기다리지 않는다
            yield (("step", data["step"]) if data["type"] == "step" else (data["type"], data))
            continue
        if mode == "messages":
            chunk, metadata = data
            # 초안 호출에만 DRAFT_TAG 를 붙였으므로, 검토·분배(JSON) 토큰은 여기서 걸러진다
            tag = next((t for t in metadata.get("tags", []) if t.startswith(DRAFT_TAG)), None)
            if tag:
                text = chunk_text(chunk.content)
                if text:
                    yield "token", (tag[len(DRAFT_TAG):], text)
            continue
        for node, update in data.items():
            if node == "__interrupt__":
                yield "interrupt", update
            elif node == "brief":
                yield "brief", update.get("brief")
                for note in update.get("notes", []):
                    yield "note", note
            elif node in ("check_assumptions", "check_brief", "check_drafts", "propose") and update:
                if update.get("brief") is not None:
                    yield "brief", update["brief"]  # 사람이 고친 브리프·방향·통합 지시
                for note in update.get("notes", []):
                    yield "note", note
            elif node == "research":
                if update.get("tool_results"):
                    yield "tools", update["tool_results"]
                yield "research", update.get("web")
            elif node == "feedback":
                yield "lessons", update["lessons"]
                if update.get("merged"):  # 자동으로 합친 것이 있을 때만
                    yield "merged", update["merged"]
                if update.get("cleanup"):  # 충돌이 있을 때만
                    yield "cleanup", update["cleanup"]
                for note in update.get("notes", []):
                    yield "note", note


def stream_office(
    graph,
    org: OrgNode,
    question: str,
    root_id: str,
    thread_id: str | None = None,
    use_web: bool = False,
    brief: DesiredState | None = None,
    auto_brief: bool = True,
    tool_inputs: dict | None = None,
    extra_validators: list[str] | None = None,
    harness_options: dict | None = None,
    step_mode: bool = False,
    quick: bool = False,
) -> Iterator[tuple[str, object]]:
    """질문 → 브리프 → (데이터 툴·웹 검색) → 분배·초안·검토·통합 진행 이벤트.

    Args:
        brief:            사용자가 화면에서 채운 최종 상태 정의 (없거나 일부만 있어도 됨)
        auto_brief:       빈 항목을 보조 모델이 채울지
        tool_inputs:      팀 업무 양식 입력값 (데이터 툴이 사용)
        extra_validators: 업무 양식이 추가로 요구하는 하네스 검증기
        harness_options:  하네스 옵션 (예: required_terms)
        step_mode:        🔀 단계마다 확인 — 브리프 뒤·팀장 분배 뒤·초안 뒤에 멈춘다 (체크포인터 필요, 기본 꺼짐)
        quick:            ⚡ 빠른 답 — root 혼자 한 번 답하고 하네스만 (분배·검토·비평 없음, 켜면 step_mode 는 무시)

    Yields:
        ("start",   {"node", "kind"})  — 어떤 에이전트가 어떤 일을 시작함 (brief/tools/research/plan/draft/review/integrate/critic)
        ("retry",   {"node", "reason"}) — 자가 교정(critic) 또는 하네스(harness) 실패로 다시 씀
        ("delegated", {"node", "children"}) — 관리자가 하위에게 업무를 넘김 (하위 결과를 기다리는 중)
        ("brief",   DesiredState)       — 정리된 업무 브리프
        ("tools",   list[ToolResult])   — 데이터 툴 결과 (주가·여행 달력 등)
        ("research", WebContext | None) — 웹 검색 결과
        ("token",   (에이전트 id, 텍스트)) — 실무자 초안 토큰 (형제 실무자들의 토큰이 섞여 온다 → id 로 구분)
        ("step",    AgentAnswer)        — 한 단계 완료 (끝난 순서. 분배 → 하위 → 상사 통합 순서는 항상 지켜진다)
        ("interrupt", ...)              — 사람의 결정을 기다리며 멈춤 (checkpointer 사용 시)
    """
    subtree(org, root_id)  # 없는 id 면 KeyError
    inputs = {
        "question": question,
        "root_id": root_id,
        "brief_input": brief,
        "auto_brief": auto_brief,
        "use_web": use_web,
        "web": None,
        "tool_inputs": tool_inputs or {},
        "tool_results": [],
        "extra_validators": extra_validators or [],
        "harness_options": harness_options or {},
        "steps": [],
        "step_mode": step_mode,
        "root_plan": None,
        "quick": quick,
    }
    yield from _events(graph, inputs, _config(org, thread_id))


def resume_step(graph, org: OrgNode, answer: dict, thread_id: str) -> Iterator[tuple[str, object]]:
    """🔀 단계 확인에서 멈춘 그래프를 사람의 답으로 이어 간다 (core/step_mode.py 의 apply_* 가 받는 모양)."""
    # 빈 dict 는 LangGraph 가 'interrupt id → 값' 표로 읽어 재개되지 않는다 → 항상 action 을 넣는다
    yield from _events(graph, Command(resume={"action": "approve", **(answer or {})}), _config(org, thread_id))


RESTART_POINTS = {"brief": "처음부터 (요청 정리 다시)", "plan": "업무 분배부터 (자료 조사 결과 유지)"}


def restart_from(
    graph, org: OrgNode, thread_id: str, point: str, question: str | None = None,
    brief: DesiredState | None = None, step_mode: bool | None = None, quick: bool | None = None,
) -> Iterator[tuple[str, object]]:
    """✏️ 질문·브리프를 고쳐 체크포인트에서 다시 — 같은 thread 안에서 갈래(fork)를 만든다.

    point="brief": 처음 입력 체크포인트에 새 질문(·브리프 입력)을 넣고 요청 정리부터 다시
    point="plan" : 자료 조사가 끝난 체크포인트에 새 브리프(·질문)를 넣고 업무 분배부터 다시 (웹·데이터 조사 결과 재사용)
    예전 갈래의 체크포인트는 그대로 남는다 (LangGraph 기록). 화면은 예전 시도의 단계를 따로 보관해 비교한다.
    quick: ⚡ 빠른 답 켜기·끄기 (None = 그대로). '👥 팀 전체로 다시' = point="brief", quick=False
    """
    config = _config(org, thread_id)
    history = list(graph.get_state_history(config))  # 최신 → 오래된 순
    wanted = ("brief",) if point == "brief" else (("work",), ("lead_plan",))
    snap = next((h for h in history if h.next == wanted or h.next in wanted), None)
    if snap is None:
        raise ValueError(f"다시 시작할 체크포인트가 없습니다 ({RESTART_POINTS.get(point, point)})")
    values = dict(snap.values)
    update: dict = {}
    if question is not None:
        update["question"] = question
    if step_mode is not None:
        update["step_mode"] = step_mode
    if quick is not None:
        update["quick"] = quick
    if point == "brief":
        if brief is not None:
            update["brief_input"] = brief
        as_node = "__start__"
    else:
        new_brief = brief or values.get("brief")
        if new_brief is None:
            raise ValueError("브리프가 없는 체크포인트입니다")
        update["brief"] = new_brief
        update["tasks"] = {values["root_id"]: new_brief.goal or update.get("question", values.get("question", ""))}
        update["root_plan"] = None
        as_node = "research"
    new_config = graph.update_state(snap.config, update, as_node=as_node)
    yield from _events(graph, None, {**config, "configurable": new_config["configurable"]})


def saved_evidence(graph, org: OrgNode, thread_id: str) -> tuple[list[ToolResult], WebContext | None]:
    """체크포인트에 남은 근거 자료 (데이터 툴 결과 · 웹 검색) — 앱을 다시 켜서 되살린 업무의 💬 수정 요청·부서장 검토가 쓴다.
    (실행 기록 runs.db 에는 근거 자료를 저장하지 않는다.) 체크포인트가 없으면 ([], None)."""
    try:
        values = graph.get_state(_config(org, thread_id)).values
    except Exception:  # noqa: BLE001 — 체크포인터 없음·읽기 실패: 근거 없이도 수정 요청은 된다
        return [], None
    return list(values.get("tool_results") or []), values.get("web")


def saved_quick(checkpointer, thread_id: str) -> bool:
    """체크포인트에 남은 ⚡ 빠른 답 표시 — 앱을 다시 켜서 결정 대기 업무를 되살릴 때 (runs.db 에는 저장하지 않는다).
    '👥 팀 전체로 다시' 뒤의 값도 체크포인트에 있다. 체크포인트가 없거나 예전 저장본(칸 없음)이면 False (팀 전체)."""
    try:
        saved = checkpointer.get_tuple({"configurable": {"thread_id": thread_id}})
    except Exception:  # noqa: BLE001 — 읽지 못하면 예전처럼 팀 전체로 보인다
        return False
    return bool(saved and saved.checkpoint.get("channel_values", {}).get("quick"))


def resume_with_decision(graph, org: OrgNode, decision: HumanDecision, thread_id: str) -> Iterator[tuple[str, object]]:
    """사람의 결정으로 멈춘 그래프를 재개한다.

    Yields:
        ("lessons", list[Lesson]) — 저장된 에이전트별 교훈
        ("merged", list[CleanupProposal])  — 새 교훈과 겹쳐 자동으로 합친 것 (있을 때만, 원래 교훈은 꺼 둠 — 되돌리기 가능)
        ("cleanup", list[CleanupProposal]) — 새 교훈과 충돌하는 옛 교훈 (있을 때만, 아직 아무것도 안 바꿈 — 사용자가 고름)
        ("note", str)             — 피드백 생성 중 경고 (fallback 사용 등)
    """
    yield from _events(graph, Command(resume=decision.model_dump()), _config(org, thread_id))
