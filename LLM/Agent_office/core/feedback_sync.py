"""피드백(교훈·결정 요약)을 git 에 올릴 수 있는 파일로 — knowledge/ 폴더 (공개 저장소에 올라가도 되는 것만).

data/runs.db 는 .gitignore 라 GitHub 에 올라가지 않는다. 그중 '다음 업무를 더 잘하게 만드는 학습'만 텍스트로 꺼내 둔다.

올리는 것
  lessons.jsonl   : 에이전트별 교훈 (팀·에이전트·칭찬/개선·문장·켜짐 여부·작성 시각)
  decisions.jsonl : 결정 요약 (팀·문의 대상·채택/반려·채택한 에이전트·직접 수정 여부·만족도·시각)
  교훈.md          : 사람이 GitHub 에서 읽기 좋게 팀·에이전트별로 묶은 교훈
  promoted_rules.yaml : 교훈에서 올린 고정 규칙 — 이 모듈이 아니라 core/config.py(add_skill_rule·add_critic_rule)가 쓴다
올리지 않는 것 (공개 저장소)
  질문·최종 답변·코멘트 원문 (보유 종목·매수가·여행 일정 같은 개인 정보 — 교훈 끝에 붙은 '사람 코멘트'도 뗀다),
  사용량·API 키 정보,
  private: true 인 팀(예: 👔 포트폴리오·자소서 팀 — 이력·경력 문서)의 교훈·결정 요약 전부 (교훈 문장에도 경력 내용이 들어갈 수 있다),
  문장에 그 업무의 질문·최종 답변·코멘트·단계별 결과(검토 코멘트·지적 포함) 글이 그대로 들어 있는 교훈
  (lesson_rows — 몇 개를 뺐는지는 교훈.md 머리와 export 결과에 남긴다.
  글자 비교뿐이라 말을 바꿔 옮긴 내용이나 짧은 사실 하나(이름·숫자)는 가려내지 못한다 — 그런 팀은 private: true 로 둔다)

언제
  - 결정·교훈이 바뀔 때마다 자동으로 다시 쓴다 — 환경변수 AGENT_OFFICE_KNOWLEDGE_DIR 가 있을 때만
    (실행용 Agent_Office_실행.bat 이 지정한다. 테스트·개발용 실행은 지정하지 않으므로 파일을 건드리지 않는다)
  - 앱 시작 때 knowledge/ 의 교훈 중 DB 에 없는 것을 가져온다 → 다른 PC 에서 clone 하면 교훈이 이어진다
  - 수동: python scripts/sync_feedback.py [export|import] [--dir 경로]
파일 내용이 그대로면 다시 쓰지 않는다 (git 에 불필요한 변경이 생기지 않게). 실패해도 업무·결정은 막지 않는다.
"""

import json
import os
import re
from collections import defaultdict
from pathlib import Path

ENV = "AGENT_OFFICE_KNOWLEDGE_DIR"
LESSONS, DECISIONS, READABLE = "lessons.jsonl", "decisions.jsonl", "교훈.md"
DECIDED = ("adopted", "rejected")
# core/feedback.py 가 교훈 끝에 붙이는 사람 코멘트 원문 — '(사람 코멘트: …)' 또는 ' 사람 코멘트: …' (결정 전 문의 기록 포함)
COMMENT = re.compile(r"\s*\(?사람 코멘트:", re.S)


def private_teams() -> set[str]:
    """team.yaml 에 private: true 인 팀 id — 이 팀들의 교훈·결정은 knowledge/ 로 내보내지도, 가져오지도 않는다."""
    from core.config import TEAMS_DIR, _team_yaml  # 앱 시작 순서와 무관하게 늦게 불러온다

    return {p.parent.name for p in TEAMS_DIR.glob("*/team.yaml") if _team_yaml(p.parent.name).get("private")}


def public_lesson(text: str) -> str:
    """공개 저장소에 올릴 교훈 문장 — 끝에 붙은 사람 코멘트 원문을 뗀다 (코멘트에 개인 정보가 들어갈 수 있다)."""
    return COMMENT.split(text, maxsplit=1)[0].rstrip()


def knowledge_dir() -> Path | None:
    value = os.getenv(ENV)
    return Path(value) if value else None


def _dump(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def _write_if_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


# ─── 문장에 그 업무의 비공개 글이 '그대로' 들어 있는 교훈은 내보내지 않는다 ─────────────────────
# '사람 코멘트:' 표시는 코드가 붙인 코멘트 사본만 가린다. 그 앞의 문장은 모델이 질문·답변·코멘트를 보고 쓴 글이고, 코멘트가 문장에
# 그대로 들어 있으면 코드는 표시를 붙이지도 않는다 (core/feedback._with_human_comment). 그래서 표시와 상관없이 글자를 견준다.
# 글자 비교뿐이다 — 말을 바꿔 옮긴 내용, 짧은 사실 하나(이름·숫자)는 가려내지 못한다.
QUOTE_MIN = 4  # 코멘트 한 줄이 통째로 들어 있는지 볼 최소 길이 (공백 뺀 글자 수 — '네'·'굿' 같은 말은 어디에나 우연히 겹친다)
# 질문·최종 답변·코멘트와 이만큼 이어서 같으면 옮겨 적은 것으로 본다 (공백 뺀 글자 수. 추정값 — 실제 교훈으로 재지 않음).
# 낱말 하나나 정해진 절 제목(개념 카탈로그에서 가장 긴 것이 12자)이 겹치는 것으로는 걸리지 않게 그보다 길게 잡았다.
COPY_RUN = 16


def _squash(text: str | None) -> str:
    """견줄 글 — 공백·줄바꿈을 모두 빼고 소문자로 (띄어쓰기만 다른 글은 같은 글로 본다)."""
    return re.sub(r"\s+", "", text or "").casefold()


def _quotes(comment: str) -> list[str]:
    """코멘트의 줄들 (_squash 한 글, QUOTE_MIN 자 이상) — 교훈 문장에 통째로 들어 있는지 볼 것."""
    return [line for line in map(_squash, comment.splitlines()) if len(line) >= QUOTE_MIN]


def _private_rows(storage) -> dict:
    """교훈이 나온 실행의 {실행 id: (질문, 결정 JSON 글, 단계별 결과 JSON 글)}. 결정이 아직 저장되지 않은 실행은 결정 자리가 None —
    앱은 교훈을 먼저 저장하고(그래프) 결정을 그 뒤에 저장한다."""
    rows = storage._run_sql(
        "SELECT id, question, decision, steps FROM runs WHERE id IN (SELECT run_id FROM lessons WHERE run_id IS NOT NULL)", ())
    return {r["id"]: (r["question"], r["decision"] or None, r["steps"] or "") for r in rows}


def _private_texts(question: str | None, decision_json: str, steps_json: str) -> tuple[list[str], list[str]]:
    """한 실행의 견줄 비공개 글 (코멘트의 줄들, [코멘트 · 질문 · 최종 답변 · 단계별 결과와 검토 코멘트·지적]) — 모두 _squash 한 글.
    단계별 결과·검토 글은 교훈 모델과 규칙 교훈이 실제로 보는 재료다 (반려한 업무는 최종 답변이 비어 이것뿐이다)."""
    decision = json.loads(decision_json) if decision_json else {}
    comment = decision.get("comment") or ""
    material = [comment, question, decision.get("final_answer")]
    for step in json.loads(steps_json) if steps_json else []:
        review = step.get("review") or {}
        material += [step.get("content"), review.get("comment"), *(review.get("issues") or [])]
    return _quotes(comment), [text for text in map(_squash, material) if text]


def _shares_run(lesson: str, text: str) -> bool:
    """lesson 과 text 에 COPY_RUN 자 이상 이어서 같은 곳이 있는가 (둘 다 _squash 한 글).

    그렇게 긴 같은 구간에는 lesson 을 반(half) 길이로 자른 칸(0 · half · 2×half …) 하나가 반드시 통째로 들어 있다. 그래서 칸이
    text 에 있을 때만 그 칸을 품은 창들을 본다 — 창을 하나씩 다 찾는 것과 결과는 같고 긴 답변을 훑는 횟수가 약 half 배 준다
    (tests/test_feedback_sync.py 가 두 방법의 결과를 견준다)."""
    half = COPY_RUN // 2
    for start in range(0, len(lesson) - half + 1, half):
        if lesson[start:start + half] in text:
            first, last = max(0, start + half - COPY_RUN), min(start, len(lesson) - COPY_RUN)
            if any(lesson[i:i + COPY_RUN] in text for i in range(first, last + 1)):
                return True
    return False


def _copies(public: str, quotes: list[str], texts: list[str]) -> bool:
    """공개할 교훈 문장에 비공개 글이 그대로 들어 있는가 — 코멘트 한 줄이 통째로, 또는 어느 글과든 COPY_RUN 자 이상 이어서."""
    lesson = _squash(public)
    return any(q in lesson for q in quotes) or any(_shares_run(lesson, text) for text in texts)


# 이미 견줘 본 결과 {(교훈 글, 견준 실행의 질문·결정·단계 지문, 기준 값): 옮겨 적었는가} — 내보내기는 결정 한 번에도 여러 번 돌고(교훈 저장 ·
# 합치기 · 결정 저장) 그때마다 모든 교훈을 긴 답변과 다시 견주면 느리다. 교훈과 그 실행의 글이 그대로면 결과도 그대로다.
_SEEN: dict[tuple, bool] = {}


def lesson_rows(storage, withheld: list | None = None) -> list[dict]:
    """공개 파일에 쓸 교훈 줄. 내보내지 않는 교훈은 withheld 에 담는다 ({id, team_id, run_id, why}).

      copied  : 문장에 그 업무의 비공개 글이 그대로 들어 있다 (_copies)
      pending : 그 업무의 결정이 아직 저장되지 않아 견줄 코멘트가 없다 — 곧이어 결정이 저장되면 다시 내보낸다
    실행 기록이 없는 교훈(합친 교훈 — run_id 없음, 다른 PC 에서 가져온 교훈)은 어느 업무에서 나왔는지 알 수 없다. 제 끝에 붙은 사람
    코멘트, 그리고 같은 팀원의 '올리지 않은 교훈'이 나온 업무의 글과 견준다 (방금 뺀 문장이 합치기를 거쳐 그대로 나가지 않게).
    그 팀원에게 결정 저장을 기다리는 교훈이 있으면 함께 기다린다. 그 밖에는 견줄 글이 없어 전처럼 내보낸다.
    """
    hidden, runs = private_teams(), _private_rows(storage)
    rows = [r for r in storage._run_sql("SELECT * FROM lessons ORDER BY created_at, id", ()) if r["team_id"] not in hidden]
    texts: dict = {}  # 이번 내보내기에서 이미 다듬어 둔 실행의 글 (_private_texts)

    def run_texts(run_id) -> tuple[list[str], list[str]]:
        if run_id not in texts:
            texts[run_id] = _private_texts(*runs[run_id])
        return texts[run_id]

    def parts(lesson: str) -> tuple[str, str]:
        """(공개할 문장, 제 끝에 붙은 사람 코멘트 원문)."""
        public, *tail = COMMENT.split(lesson, maxsplit=1)
        return public.rstrip(), tail[0].rstrip().removesuffix(")") if tail else ""

    why: dict[int, str] = {}  # {교훈 번호: 내보내지 않는 까닭}
    held_runs: dict[tuple, set] = defaultdict(set)  # {(팀, 팀원): 그 팀원의 교훈이 copied 로 빠진 실행들}
    waiting: set[tuple] = set()  # 결정 저장을 기다리는 교훈이 있는 (팀, 팀원)
    for r in rows:  # 1) 실행 기록이 있는 교훈 — 그 실행의 글과 견준다
        if r["run_id"] not in runs:
            continue
        who, run = (r["team_id"], r["agent_id"]), runs[r["run_id"]]
        if run[1] is None:
            why[r["id"]] = "pending"
            waiting.add(who)
            continue
        seen = (r["lesson"], tuple(map(hash, run)), QUOTE_MIN, COPY_RUN)
        if seen not in _SEEN:
            public, own = parts(r["lesson"])
            quotes, known = run_texts(r["run_id"])
            _SEEN[seen] = _copies(public, [*quotes, *_quotes(own)], [*known, _squash(own)])
        if _SEEN[seen]:
            why[r["id"]] = "copied"
            held_runs[who].add(r["run_id"])
    for r in rows:  # 2) 실행 기록이 없는 교훈 — 제 끝의 코멘트 + 같은 팀원의 '빠진 교훈'이 나온 실행의 글
        if r["run_id"] in runs:
            continue
        who = (r["team_id"], r["agent_id"])
        if who in waiting:
            why[r["id"]] = "pending"
            continue
        related = sorted(held_runs.get(who, ()))
        seen = (r["lesson"], tuple(tuple(map(hash, runs[i])) for i in related), QUOTE_MIN, COPY_RUN)
        if seen not in _SEEN:
            public, own = parts(r["lesson"])
            quotes, known = _quotes(own), [_squash(own)]
            for i in related:
                more_quotes, more_known = run_texts(i)
                quotes, known = quotes + more_quotes, known + more_known
            _SEEN[seen] = _copies(public, quotes, known)
        if _SEEN[seen]:
            why[r["id"]] = "copied"
    out = []
    for r in rows:
        if r["id"] in why:
            if withheld is not None:
                withheld.append({"id": r["id"], "team_id": r["team_id"], "run_id": r["run_id"], "why": why[r["id"]]})
            continue
        public = parts(r["lesson"])[0]
        out.append({
            "team_id": r["team_id"], "agent_id": r["agent_id"], "kind": r["kind"], "lesson": public,
            "active": bool(r["active"]), "created_at": r["created_at"], "run_id": r["run_id"] or "",
            **({"hits": r["hits"]} if r["hits"] > 1 else {}),  # 반복 횟수는 2회 이상일 때만 (기존 줄이 바뀌지 않게)
            **({"active_at": r["active_at"]} if r["active_at"] else {}),  # 켜짐을 바꾼 시각은 바꾼 적이 있을 때만
        })
    return out


def withheld_note(withheld: list[dict]) -> str:
    """문장에 비공개 글이 그대로 들어 있어 뺀 교훈을 알리는 한 줄 (교훈.md 머리 · export 결과 · 앱 결과 화면). 없으면 ''.
    번호는 앱의 📚 교훈 관리에 보이는 #번호 — 어느 교훈인지 찾아 고칠 수 있게 (조용히 빼지 않는다)."""
    by_team: dict[str, list[str]] = defaultdict(list)
    for w in withheld:
        if w["why"] == "copied":
            by_team[w["team_id"]].append(f"#{w['id']}")
    if not by_team:
        return ""
    where = ", ".join(f"{team} {' · '.join(ids)}" for team, ids in sorted(by_team.items()))
    return (f"🔒 올리지 않은 교훈 {sum(map(len, by_team.values()))}개 ({where}) — 그 업무의 질문·답변·코멘트에 있던 글이 문장에 "
            "그대로 들어 있어 공개 knowledge 파일에서 뺐습니다. 앱의 📚 교훈 관리에서 그 번호의 문장을 다른 업무에도 통하는 말로 "
            "고치면 올라갑니다 (이 PC 에서는 고치지 않아도 그대로 쓰입니다).")


def decision_rows(storage) -> list[dict]:
    """결정 요약 — 질문·답변·코멘트 원문은 넣지 않는다."""
    placeholders = ",".join("?" * len(DECIDED))
    rows = storage._run_sql(
        f"SELECT id, team_id, root_id, status, decision, created_at, decided_at FROM runs "
        f"WHERE status IN ({placeholders}) ORDER BY created_at, id", DECIDED,
    )
    out, hidden = [], private_teams()
    for r in rows:
        if r["team_id"] in hidden:
            continue
        decision = json.loads(r["decision"]) if r["decision"] else {}
        out.append({
            "run_id": r["id"], "team_id": r["team_id"], "root_id": r["root_id"], "status": r["status"],
            "adopted_agent": decision.get("adopted_node_id") or "", "edited": bool(decision.get("edited")),
            "score": decision.get("score"), "commented": bool((decision.get("comment") or "").strip()),
            "created_at": r["created_at"], "decided_at": r["decided_at"] or "",
        })
    return out


def readable(lessons: list[dict], decisions: list[dict], note: str = "") -> str:
    """교훈.md — 팀 → 에이전트별 교훈 (최신 먼저), 팀마다 결정 수·평균 만족도. note = 뺀 교훈 안내 (withheld_note, 있을 때만 한 줄)."""
    by_team: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for item in lessons:
        by_team[item["team_id"]][item["agent_id"]].append(item)
    stats: dict[str, list[dict]] = defaultdict(list)
    for d in decisions:
        stats[d["team_id"]].append(d)
    lines = [
        "# 에이전트 교훈 (자동 생성 — 직접 고치지 마세요)",
        "",
        "사람이 결과를 채택·반려할 때 에이전트마다 만든 교훈입니다. 다음 업무부터 해당 에이전트의 프롬프트에 들어갑니다.",
        "원본은 `data/runs.db`, 이 파일은 `core/feedback_sync.py` 가 만듭니다 (질문·답변 원문은 올리지 않음).",
        "👍 = 유지할 점 · 🔧 = 고칠 점 · ~~취소선~~ = 화면에서 끈 교훈",
        "",
        *([note, ""] if note else []),
    ]
    for team in sorted(set(by_team) | set(stats)):
        ds = stats.get(team, [])
        scores = [d["score"] for d in ds if isinstance(d.get("score"), int)]
        adopted = sum(d["status"] == "adopted" for d in ds)
        summary = f"결정 {len(ds)}건 (채택 {adopted} · 반려 {len(ds) - adopted})" + (
            f" · 평균 만족도 {sum(scores) / len(scores):.1f}/5" if scores else "")
        lines += [f"## {team}", "", summary, ""]
        for agent in sorted(by_team.get(team, {})):
            lines.append(f"### {agent}")
            for item in sorted(by_team[team][agent], key=lambda x: x["created_at"], reverse=True):
                hits = f" · 피드백 {item['hits']}회 반복" if item.get("hits", 1) > 1 else ""
                text = f"{'👍' if item['kind'] == 'praise' else '🔧'} {item['lesson']} ({item['created_at'][:10]}{hits})"
                lines.append(f"- {text}" if item["active"] else f"- ~~{text}~~")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export(storage, dest: Path) -> dict:
    """DB → knowledge/ 파일. 바뀐 파일 이름 목록과 개수를 돌려준다.
    withheld = 문장에 비공개 글이 그대로 들어 있어 뺀 교훈 수 (withheld_note = 그것을 알리는 한 줄), pending = 결정 저장을 기다리는 교훈 수,
    held = 그 교훈들 ({id, team_id, run_id, why} — 앱 결과 화면이 '이번 업무의 것'만 골라 알린다)."""
    dest.mkdir(parents=True, exist_ok=True)
    held: list[dict] = []
    lessons, decisions = lesson_rows(storage, held), decision_rows(storage)
    note = withheld_note(held)
    changed = [name for name, text in (
        (LESSONS, _dump(lessons)), (DECISIONS, _dump(decisions)), (READABLE, readable(lessons, decisions, note)),
    ) if _write_if_changed(dest / name, text)]
    copied = sum(w["why"] == "copied" for w in held)
    return {"lessons": len(lessons), "decisions": len(decisions), "changed": changed,
            "withheld": copied, "pending": len(held) - copied, "withheld_note": note, "held": held}


def import_lessons(storage, src: Path, aligned: list | None = None) -> int:
    """knowledge/lessons.jsonl 의 교훈 중 DB 에 없는 것을 넣는다 (팀·에이전트·문장·작성 시각이 같으면 같은 교훈). 넣은 개수.

    이미 있는 교훈은 켜짐·반복 횟수만 맞춘다 (바꾼 교훈 번호를 aligned 에 담는다):
      켜짐 = 더 나중에 바꾼 쪽을 따른다 (active_at — 켜고 끌 때마다 남기는 시각). 파일이 더 나중이면 이 PC 를 파일에 맞추고,
             이 PC 가 더 나중이면 그대로 둔다 (곧이어 내보내기가 파일을 이 PC 상태로 쓴다).
             → 다른 PC 에서 합친 것(원래 교훈 끔)도, 다시 켠 것·합치기 되돌리기도 전해지고, 옛 파일이 나중 선택을 덮지 않는다.
             두 쪽 다 시각이 없거나(이 칸이 생기기 전 기록) 같으면 꺼진 쪽 — 끄기는 지우지 않아 되돌릴 수 있다.
      반복 횟수 = 큰 쪽 (횟수는 합칠 때만 늘어난다).
    """
    path = src / LESSONS
    if not path.exists():
        return 0
    have: dict[tuple, list] = {}  # 코멘트 뗀 문장끼리 비교
    for r in storage._run_sql("SELECT id, team_id, agent_id, lesson, created_at, active, hits, active_at FROM lessons", ()):
        have.setdefault((r["team_id"], r["agent_id"], public_lesson(r["lesson"]), r["created_at"]), []).append(r)
    new, hidden = [], private_teams()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item["team_id"] in hidden:
            continue
        key = (item["team_id"], item["agent_id"], item["lesson"], item["created_at"])
        if key not in have:
            have[key] = []
            new.append(item)
            continue
        for r in have[key]:
            mine, theirs = r["active_at"] or "", item.get("active_at") or ""  # ISO 시각 글자 — 글자 비교가 곧 시간 순서
            active, active_at = bool(r["active"]), r["active_at"]
            if theirs > mine:
                active, active_at = bool(item.get("active", True)), theirs
            elif theirs == mine:
                active = active and bool(item.get("active", True))
            hits = max(r["hits"], int(item.get("hits", 1)))
            if (active, hits, active_at) != (bool(r["active"]), r["hits"], r["active_at"]):
                storage._run_sql("UPDATE lessons SET active=?, hits=?, active_at=? WHERE id=?",
                                 (int(active), hits, active_at, r["id"]))
                if aligned is not None:
                    aligned.append(r["id"])
    if new:
        storage.insert_lessons_raw(new)
    return len(new)


def sync(storage, folder: Path | None = None, *, pull: bool = False) -> dict | None:
    """자동 동기화 (환경변수로 켠 경우만). pull=True 면 먼저 가져온 뒤 내보낸다. 실패는 삼킨다."""
    folder = folder or knowledge_dir()
    if folder is None:
        return None
    try:
        aligned: list = []
        imported = import_lessons(storage, folder, aligned) if pull else 0
        return {**export(storage, folder), "imported": imported, "aligned": len(aligned)}
    except Exception as e:  # noqa: BLE001 — 동기화 실패가 업무·결정을 막지 않게
        return {"error": f"{type(e).__name__}: {e}"}
