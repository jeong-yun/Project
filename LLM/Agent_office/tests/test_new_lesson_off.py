"""결정 결과 화면의 새 교훈 — 문장을 보고 바로 끌 수 있는지 (prompt_ui.render_new_lessons).

교훈은 승인 단계 없이 저장하자마자 켜지고 다음 업무마다 프롬프트에 들어간다. 그래서 결과 화면에서 문장이 이상하면
한 번에 끌 수 있어야 한다 (지우지 않는다 — 다시 켤 수 있다). 모든 모델 호출은 가짜 모델로 — 실제 키·비용 없음.
"""

from streamlit.testing.v1 import AppTest

from core.schemas import CleanupProposal, Lesson, LessonSet
from core.storage import Storage
from tests.fakes import Script, make_critic, make_delegation, make_review
from tests.test_progress_followup import _open, app_env, wait_for  # noqa: F401 — app_env 는 pytest 준비 함수

OFF, ON = "⏸ 끄기", "▶ 다시 켜기"
NEW = [Lesson(agent_id="lead", kind="improve", lesson="모든 주장에 출처를 단다"),
       Lesson(agent_id="staff_x", kind="praise", lesson="표 형식을 유지한다")]  # staff_x = 조직도에 없는 id 도 그대로 보인다


def page(db, lessons, merged=(), with_storage=True):
    """render_new_lessons 만 그리는 화면 (app.py 의 결과 화면이 부르는 것과 같은 인자)."""
    import prompt_ui
    from core.config import load_models, load_ranks, load_team
    from core.storage import Storage

    prompt_ui.configure(prompt_ui.Ctx(storage=Storage(db) if with_storage else None, ranks=load_ranks(), models=load_models()))
    prompt_ui.render_new_lessons(load_team("concept"), list(lessons), "r1", list(merged), key="new_r1")


def active(db) -> dict[str, bool]:
    return {r["lesson"]: bool(r["active"]) for r in Storage(db).list_lessons("concept")}


def test_new_lesson_can_be_switched_off_and_on_again(tmp_path):
    db = tmp_path / "runs.db"
    Storage(db).add_lessons("concept", "r1", NEW)
    at = AppTest.from_function(page, args=(db, NEW), default_timeout=30).run()
    assert not at.exception, at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert "모든 주장에 출처를 단다" in shown and "표 형식을 유지한다" in shown and "staff_x" in shown
    assert [b.label for b in at.button] == [OFF, OFF]  # 교훈마다 하나씩 — 지우기 단추는 두지 않는다

    at = at.button[0].click().run()
    assert active(db) == {"모든 주장에 출처를 단다": False, "표 형식을 유지한다": True}  # 누른 것만 꺼진다 (지우지 않음)
    assert [b.label for b in at.button] == [ON, OFF]
    assert any("껐습니다" in s.value for s in at.success) and any("꺼 둠" in c.value for c in at.caption)

    at = at.button[0].click().run()
    assert active(db) == {"모든 주장에 출처를 단다": True, "표 형식을 유지한다": True}
    assert [b.label for b in at.button] == [OFF, OFF] and any("켰습니다" in s.value for s in at.success)


def test_lesson_merged_into_an_older_one_has_no_switch_here(tmp_path):
    """같은 피드백이 다시 와서 자동으로 합쳐진 교훈은 이미 꺼져 있고 합친 교훈이 대신 들어간다 —
    여기서 '다시 켜기'를 주면 같은 지시가 두 번 들어간다. 되돌리기는 그 아래 '🔁' 칸에서 한다."""
    from core.feedback import merge_lessons

    db = tmp_path / "runs.db"
    storage = Storage(db)
    old = storage.add_lessons("concept", None, [Lesson(agent_id="lead", kind="improve", lesson="주장에 출처를 단다")])[0]
    new = storage.add_lessons("concept", "r1", NEW)[0]
    p = CleanupProposal(team_id="concept", agent_id="lead", ids=[old, new], new_id=new, relation="overlap", kind="improve",
                        merged="모든 주장에 출처를 단다", reason="같은 지시", by="model", hits=2)
    p = p.model_copy(update={"merged_id": merge_lessons(storage, p)})
    at = AppTest.from_function(page, args=(db, NEW, [p]), default_timeout=30).run()
    assert not at.exception, at.exception
    assert [b.label for b in at.button] == [OFF]  # 합쳐지지 않은 교훈(표 형식)만 끌 수 있다
    assert any("합쳐" in c.value and f"#{p.merged_id}" in c.value for c in at.caption)


def test_new_lessons_without_storage_or_without_a_saved_row_show_text_only(tmp_path):
    db = tmp_path / "runs.db"
    Storage(db)  # 교훈을 저장하지 않은 저장소 (저장에 실패했거나 다른 실행의 화면)
    for with_storage in (True, False):
        at = AppTest.from_function(page, args=(db, NEW, (), with_storage), default_timeout=30).run()
        assert not at.exception, at.exception
        assert "모든 주장에 출처를 단다" in " ".join(m.value for m in at.markdown) and len(at.button) == 0


def test_app_result_screen_has_the_switch_for_each_new_lesson(app_env, org, use_script, tmp_path):
    """웹 검색이 켜진 실행의 결과 화면은 새 교훈을 기본 '꺼 둠(▶ 다시 켜기)'으로 보여 주고, 사람이 켜고 다시 끌 수 있다."""
    gate, draft_gate = app_env
    gate.set()
    draft_gate.set()

    def delegation(messages):
        text = messages[-1].content
        return make_delegation("gm_research", "gm_action") if "gm_research" in text else make_delegation("am_fact", "staff_draft")

    use_script(Script(
        text="초안 [1]", Delegation=delegation, ReviewResult=make_review(verdict="approve", score=9, answer="보완안"),
        CriticResult=make_critic(5),
        LessonSet=LessonSet(lessons=[Lesson(agent_id=n.id, kind="improve", lesson=f"{n.id} 는 출처를 먼저 적는다") for n in org.walk()])))
    at = _open().run()
    at = at.selectbox(key="dept_task_research").set_value("general:free").run()
    at.text_area(key="q_text").input("양자컴퓨팅 요약")
    at = next(b for b in at.button if b.label == "맡기기").click().run()
    assert not at.exception, at.exception
    at = wait_for(lambda: (lambda a: a if any(b.label == "✅ 이 안으로 채택" for b in a.button) else None)(_open().run()), 60)
    at = next(b for b in at.button if b.label == "✅ 이 안으로 채택").click().run()
    assert not at.exception, at.exception
    at = _open().run()
    db = tmp_path / "data" / "runs.db"
    rows = Storage(db).list_lessons("general")
    switches = [b for b in at.button if b.label == ON]
    assert rows and all(not r["active"] for r in rows) and len(switches) == len(rows)
    assert any("외부 자료" in c.value and "꺼 둔 채로 저장" in c.value for c in at.caption)

    at = switches[0].click().run()
    assert not at.exception, at.exception
    assert sum(bool(r["active"]) for r in Storage(db).list_lessons("general")) == 1
    assert sum(b.label == OFF for b in at.button) == 1 and sum(b.label == ON for b in at.button) == len(rows) - 1

    off_btn = next(b for b in at.button if b.label == OFF)
    at = off_btn.click().run()
    assert not at.exception, at.exception
    assert all(not r["active"] for r in Storage(db).list_lessons("general"))
