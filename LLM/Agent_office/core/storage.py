"""실행 이력·교훈 저장소 (SQLite 파일: data/runs.db).

테이블
  runs    : 질문 1건의 기록 (단계별 결과, 사람의 결정)
  run_followups : 그 실행의 💬 결정 전 수정 대화 (요청·답·수정본 전문·부서장 검토) — 앱을 다시 켠 뒤에도 보이게
  lessons : 사람의 결정에서 만든 에이전트별 교훈 → 다음 실행 때 시스템 프롬프트에 주입

저장 정책 (사람이 피드백을 남긴 것만 보관)
  - 사람이 채택/반려한 실행(adopted / rejected)  → 보관 (+ 교훈 저장)
  - 결정 없이 버려진 실행(reviewing / awaiting_human / error) → 삭제 대상
      · 같은 화면에서 새 질문을 하면 직전 미결정 실행을 바로 삭제
      · '결과 버리기' 버튼으로 즉시 삭제
      · 앱 시작 시 오래된(settings.yaml storage.purge_undecided_after_hours) 미결정 실행 일괄 삭제
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from core.memo import SigCache, file_sig
from core.schemas import AgentAnswer, HumanDecision, Lesson

DECIDED = ("adopted", "rejected")

SCHEMA = """
CREATE TABLE IF NOT EXISTS run_monitor (
    run_id      TEXT PRIMARY KEY,           -- ⏱ 호출 모니터 기록 (core/call_monitor.py dump) + 고쳐 다시 전 시도
    data        TEXT NOT NULL               -- JSON {"calls": [...], "interventions": [...], "attempts": [...]}
);

CREATE TABLE IF NOT EXISTS run_followups (
    run_id      TEXT PRIMARY KEY,           -- 💬 결정 전 수정 대화 (core/followup.py dump_turns) — 이 PC 에만 둔다 (knowledge/ 로 내보내지 않는다)
    data        TEXT NOT NULL               -- JSON list[FollowupTurn] (수정본 전문이 들어 있어 runs 와 따로 둔다 — 목록 조회에 딸려 오지 않게)
);

CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,           -- 실행 id (= LangGraph thread_id)
    team_id     TEXT NOT NULL,
    root_id     TEXT NOT NULL,              -- 질문을 받은 에이전트(supervisor) id
    question    TEXT NOT NULL,
    steps       TEXT NOT NULL DEFAULT '[]', -- JSON list[AgentAnswer] (타임라인)
    status      TEXT NOT NULL,              -- reviewing | awaiting_human | adopted | rejected | error
    decision    TEXT,                       -- JSON HumanDecision
    created_at  TEXT NOT NULL,
    decided_at  TEXT
);
CREATE TABLE IF NOT EXISTS lessons (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id     TEXT NOT NULL,
    agent_id    TEXT NOT NULL,              -- 조직도의 에이전트 id
    run_id      TEXT,
    kind        TEXT NOT NULL,              -- praise | improve
    lesson      TEXT NOT NULL,
    active      INTEGER NOT NULL DEFAULT 1, -- 0 이면 프롬프트에 주입하지 않음
    created_at  TEXT NOT NULL,
    hits        INTEGER NOT NULL DEFAULT 1, -- 같은 지시를 피드백에서 받은 횟수 (겹치는 교훈을 합칠 때 더한다 → 프롬프트에서 강조)
    active_at   TEXT,                       -- 켜짐을 마지막으로 바꾼 시각 (없으면 바꾼 적 없음) — PC 두 대가 다를 때 나중 것을 따른다 (feedback_sync)
    promoted_to TEXT                        -- 고정 규칙으로 올린 곳 (공백으로 나눈 skill·critic·code, 없으면 NULL) — core/feedback.py promote_lesson
);
CREATE INDEX IF NOT EXISTS idx_lessons_team_agent ON lessons(team_id, agent_id, active);
CREATE TABLE IF NOT EXISTS usage (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL NOT NULL,              -- 호출이 끝난 시각 (epoch 초)
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    key_id        TEXT NOT NULL,              -- API 키 지문 (sha256 앞 12자리, 키 없음 = '')
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    calls         INTEGER NOT NULL DEFAULT 1,
    cost_usd      REAL,                       -- 기록 당시 가격표로 계산한 추정 비용 (가격 미등록 = NULL)
    team_id       TEXT NOT NULL DEFAULT '',
    run_id        TEXT NOT NULL DEFAULT '',
    purpose       TEXT NOT NULL DEFAULT '',
    agent_id      TEXT NOT NULL DEFAULT ''    -- 조직도의 에이전트 id (팀원별 사용량 — 워크플로우 밖 호출은 '')
);
CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage(ts);
CREATE TABLE IF NOT EXISTS api_keys (
    key_id      TEXT PRIMARY KEY,             -- 키 원문은 저장하지 않는다
    provider    TEXT NOT NULL,
    masked      TEXT NOT NULL,                -- 화면 표시용 '앞 3자…뒤 4자'
    label       TEXT NOT NULL DEFAULT '',     -- 사람이 붙인 이름 (예: 회사 OpenAI 키)
    first_seen  REAL NOT NULL,
    last_seen   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS price_overrides (
    model         TEXT PRIMARY KEY,           -- 화면 '⚙️ 가격표'에서 고친 가격 (config/pricing.yaml 보다 우선)
    input         REAL NOT NULL,
    output        REAL NOT NULL,
    cached_input  REAL
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


_read_caches: dict[str, SigCache] = {}  # DB 파일 경로 → 읽기 결과 캐시 (같은 파일을 여는 Storage 객체끼리 공유)


def _read_cache(db_path: Path) -> SigCache:
    return _read_caches.setdefault(str(db_path.resolve()), SigCache())


class Storage:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._reads = _read_cache(self.db_path)
        with closing(self._connect()) as conn, conn:
            self._migrate(conn)
            conn.executescript(SCHEMA)
            # WAL 모드면 쓰기가 -wal 파일에 먼저 쌓이므로 그 파일도 지문에 넣는다 (기본 모드는 DB 파일만 보면 된다)
            wal = conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        self._extra_sig_files = (f"{self.db_path}-wal",) if wal else ()
        self.team_links: dict[str, tuple[str, str]] = {}  # {새 팀 id: (옛 팀 id, 옛 업무를 고를 말)} — set_team_links
        # 교훈·결정 요약을 knowledge/ 와 맞춘다 (AGENT_OFFICE_KNOWLEDGE_DIR 가 있을 때만 — core/feedback_sync.py)
        self._sync_feedback(pull=True)

    def _sync_feedback(self, pull: bool = False) -> None:
        from core import feedback_sync  # 순환 import 방지

        self.last_feedback_sync = feedback_sync.sync(self, pull=pull)

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """이전 버전(직급 일렬 구조) DB 를 새 구조로 옮긴다.

        - lessons.rank_id → agent_id 로 이름 변경 (교훈은 보존)
        - 옛 runs 테이블(형식이 다름)은 runs_legacy 로 이름만 바꿔 보존 (화면에는 표시하지 않음)
        """
        def columns(table: str) -> set[str]:
            return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}

        if "rank_id" in columns("lessons"):
            conn.execute("ALTER TABLE lessons RENAME COLUMN rank_id TO agent_id")
            conn.execute("DROP INDEX IF EXISTS idx_lessons_team_rank")
        lesson_columns = columns("lessons")
        if lesson_columns and "hits" not in lesson_columns:  # 반복 횟수 칸 추가 (예전 교훈은 1회)
            conn.execute("ALTER TABLE lessons ADD COLUMN hits INTEGER NOT NULL DEFAULT 1")
        if lesson_columns and "active_at" not in lesson_columns:  # 켜짐을 바꾼 시각 칸 추가 (예전 교훈은 비어 있음)
            conn.execute("ALTER TABLE lessons ADD COLUMN active_at TEXT")
        if lesson_columns and "promoted_to" not in lesson_columns:  # 고정 규칙으로 올린 곳 칸 추가 (예전 교훈은 비어 있음)
            conn.execute("ALTER TABLE lessons ADD COLUMN promoted_to TEXT")
        if "start_rank" in columns("runs"):
            conn.execute("ALTER TABLE runs RENAME TO runs_legacy")
        usage_columns = columns("usage")
        if usage_columns and "agent_id" not in usage_columns:  # 팀원별 사용량 칸 추가 (예전 기록은 '')
            conn.execute("ALTER TABLE usage ADD COLUMN agent_id TEXT NOT NULL DEFAULT ''")

    def _connect(self) -> sqlite3.Connection:
        # 동시 실행(형제 에이전트)·사용량 기록이 한꺼번에 쓰므로 잠금을 넉넉히 기다린다
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row  # row["컬럼명"] 으로 접근
        return conn

    def _execute(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        if sql.lstrip().upper().startswith("SELECT"):
            # 읽기는 DB 파일이 그대로면 직전 결과를 쓴다 (화면을 다시 그릴 때마다 같은 조회를 되풀이하지 않게).
            # 어느 스레드·Storage 객체가 쓰든 파일 수정 시각이 바뀌므로 자동으로 다시 읽는다 (core/memo.py)
            sig = file_sig(self.db_path, *self._extra_sig_files)
            return self._reads.get((sql, params), sig, lambda: self._run_sql(sql, params))
        return self._run_sql(sql, params)

    def _run_sql(self, sql: str, params: tuple) -> list[sqlite3.Row]:
        # closing: 연결 닫기 / 두 번째 conn: 오류 없으면 commit, 오류면 rollback
        with closing(self._connect()) as conn, conn:
            return conn.execute(sql, params).fetchall()

    # ─── 나뉜 팀의 옛 기록 (예: travel → 국내·해외 여행팀) ─────────────────────
    # DB 의 team_id 는 고치지 않는다. 새 팀으로 읽을 때 옛 팀 id 의 기록을 함께 읽을 뿐이다 (사용자 데이터 보존).

    def set_team_links(self, links: dict[str, tuple[str, str]]) -> None:
        """{새 팀 id: (옛 팀 id, 옛 업무 질문에서 찾을 말)} — team.yaml 의 legacy 에서 만든다 (화면을 그릴 때마다 불러도 됨)."""
        self.team_links = dict(links)

    def _team_ids(self, team_id: str) -> tuple[str, ...]:
        link = self.team_links.get(team_id)
        return (team_id, link[0]) if link else (team_id,)

    def team_for(self, team_id: str, question: str = "") -> str:
        """기록의 팀 id → 지금 팀 id. 옛 팀이면 질문에 그 팀의 말이 있는 새 팀 (없으면 id 순으로 첫 새 팀)."""
        heirs = sorted(new for new, (old, _) in self.team_links.items() if old == team_id)
        if not heirs:
            return team_id
        return next((new for new in heirs if self.team_links[new][1] and self.team_links[new][1] in question), heirs[0])

    def owns_run(self, team_id: str, row: dict) -> bool:
        """이 팀 화면에 보일 기록인가. 옛 팀 기록은 질문에 이 팀의 말이 있거나, 어느 새 팀의 말도 없을 때 (숨기는 기록 없음)."""
        if row["team_id"] == team_id:
            return True
        link = self.team_links.get(team_id)
        if not link or row["team_id"] != link[0]:
            return False
        heirs = [new for new, (old, _) in self.team_links.items() if old == link[0]]
        matched = [new for new in heirs if self.team_links[new][1] and self.team_links[new][1] in (row.get("question") or "")]
        return not matched or team_id in matched

    @staticmethod
    def _in(ids: tuple[str, ...]) -> str:
        return "team_id IN (" + ",".join("?" * len(ids)) + ")"

    # ─── runs ────────────────────────────────────────────────────

    def create_run(self, run_id: str, team_id: str, root_id: str, question: str) -> None:
        self._execute(
            "INSERT INTO runs (id, team_id, root_id, question, status, created_at) VALUES (?,?,?,?,?,?)",
            (run_id, team_id, root_id, question, "reviewing", _now()),
        )

    def save_steps(self, run_id: str, steps: list[AgentAnswer], status: str) -> None:
        payload = json.dumps([s.model_dump() for s in steps], ensure_ascii=False)
        self._execute("UPDATE runs SET steps=?, status=? WHERE id=?", (payload, status, run_id))

    def save_decision(self, run_id: str, decision: HumanDecision) -> None:
        status = "adopted" if decision.action == "adopt" else "rejected"
        self._execute(
            "UPDATE runs SET decision=?, status=?, decided_at=? WHERE id=?",
            (decision.model_dump_json(), status, _now(), run_id),
        )
        self._sync_feedback()

    def get_run(self, run_id: str) -> dict | None:
        rows = self._execute("SELECT * FROM runs WHERE id=?", (run_id,))
        return self._run_row(rows[0]) if rows else None

    def list_runs(self, team_id: str | None = None, limit: int = 50) -> list[dict]:
        if team_id:
            ids = self._team_ids(team_id)  # 나뉜 팀이면 옛 팀 기록도 (질문의 말로 골라서)
            rows = self._execute(
                f"SELECT * FROM runs WHERE {self._in(ids)} ORDER BY created_at DESC LIMIT ?", (*ids, limit * len(ids))
            )
            return [self._run_row(r) for r in rows if self.owns_run(team_id, dict(r))][:limit]
        rows = self._execute("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,))
        return [self._run_row(r) for r in rows]

    def delete_run(self, run_id: str) -> None:
        """실행 기록 삭제 (사람 피드백이 없는 불필요한 결과 정리용).

        결정이 저장되지 않은 업무에 교훈이 남아 있으면(결정 반영 중 멈춘 경우) 함께 지운다 — 남겨 두면 견줄 글(질문·답변)이 없어져,
        검사를 받지 못한 문장이 공개 knowledge/ 로 나간다 (core/feedback_sync.py). 결정이 저장된 업무의 교훈은 건드리지 않는다."""
        self._execute("DELETE FROM lessons WHERE run_id=? AND EXISTS (SELECT 1 FROM runs WHERE id=? AND decision IS NULL)",
                      (run_id, run_id))
        self._execute("DELETE FROM runs WHERE id=?", (run_id,))
        self._execute("DELETE FROM run_monitor WHERE run_id=?", (run_id,))
        self._execute("DELETE FROM run_followups WHERE run_id=?", (run_id,))

    def save_followups(self, run_id: str, data: str) -> None:
        """💬 수정 대화 전체(JSON — core/followup.dump_turns)를 실행과 함께 저장한다. 대화가 늘 때마다 통째로 덮어쓴다."""
        self._execute("INSERT OR REPLACE INTO run_followups (run_id, data) VALUES (?,?)", (run_id, data))

    def get_followups(self, run_id: str) -> str:
        """저장된 수정 대화 JSON (없으면 '' — 대화가 없던 실행·이 표가 생기기 전의 기록)."""
        rows = self._execute("SELECT data FROM run_followups WHERE run_id=?", (run_id,))
        return rows[0]["data"] if rows else ""

    def save_monitor(self, run_id: str, data: dict) -> None:
        """⏱ 호출 모니터 기록을 실행과 함께 저장 (🕘 지난 업무에서 다시 본다)."""
        self._execute("INSERT OR REPLACE INTO run_monitor (run_id, data) VALUES (?,?)",
                      (run_id, json.dumps(data, ensure_ascii=False, default=str)))

    def get_monitor(self, run_id: str) -> dict | None:
        rows = self._execute("SELECT data FROM run_monitor WHERE run_id=?", (run_id,))
        return json.loads(rows[0]["data"]) if rows else None

    def set_status(self, run_id: str, status: str) -> None:
        """상태만 바꾼다 (💬 추가 질문 중 followup_running ↔ awaiting_human — 서버를 다시 켜면 끊긴 질문을 알아채려고)."""
        self._execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))

    def monitor_history(self, team_id: str, limit: int = 10) -> list[dict]:
        """이 팀 최근 실행들의 ⏱ 호출 기록 (호출 dict 목록) — 📊 남은 시간 추정용 (core/progress.py)."""
        ids = self._team_ids(team_id)
        rows = self._execute(
            f"SELECT m.data FROM run_monitor m JOIN runs r ON r.id = m.run_id WHERE r.{self._in(ids)} "
            "ORDER BY r.created_at DESC LIMIT ?", (*ids, limit))
        out: list[dict] = []
        for row in rows:
            try:
                out.extend(c for c in (json.loads(row["data"]).get("calls") or []) if isinstance(c, dict))
            except (ValueError, AttributeError):
                continue
        return out

    def undecided_run_ids(self) -> set[str]:
        """아직 최종 결정(채택·반려)이 끝나지 않아 체크포인트를 남겨 두어야 하는 실행 id 집합."""
        placeholders = ",".join("?" * len(DECIDED))
        rows = self._execute(f"SELECT id FROM runs WHERE status NOT IN ({placeholders})", DECIDED)
        return {r["id"] for r in rows}

    def purge_undecided(self, older_than_hours: float) -> list[str]:
        """결정 없이 남은 오래된 실행을 삭제하고, 삭제한 id 목록을 반환 (체크포인트도 지우도록)."""
        cutoff = (datetime.now() - timedelta(hours=older_than_hours)).isoformat(timespec="seconds")
        placeholders = ",".join("?" * len(DECIDED))
        rows = self._execute(
            f"SELECT id FROM runs WHERE status NOT IN ({placeholders}) AND created_at < ?", (*DECIDED, cutoff)
        )
        ids = [r["id"] for r in rows]
        for run_id in ids:
            self.delete_run(run_id)
        return ids

    @staticmethod
    def _run_row(row: sqlite3.Row) -> dict:
        run = dict(row)
        run["steps"] = [AgentAnswer(**s) for s in json.loads(run["steps"])]
        run["decision"] = HumanDecision.model_validate_json(run["decision"]) if run["decision"] else None
        return run

    # ─── lessons ─────────────────────────────────────────────────

    def add_lessons(self, team_id: str, run_id: str | None, lessons: list[Lesson], hits: int = 1, active: bool = True) -> list[int]:
        """교훈을 넣고 새 번호(id)를 넣은 순서대로 돌려준다 (교훈 정리 제안이 '새 교훈'을 가리킬 때 쓴다).
        hits: 같은 지시를 받은 횟수 — 겹치는 교훈을 합친 교훈이면 원래 교훈들의 횟수 합.
        active: False 면 꺼 둔 채로 저장한다 (외부 자료를 읽은 실행의 새 교훈 — 사람이 확인하고 켤 때까지 프롬프트에 넣지 않음)."""
        now = _now()
        on = int(bool(active))
        with closing(self._connect()) as conn, conn:
            ids = [
                conn.execute(
                    "INSERT INTO lessons (team_id, agent_id, run_id, kind, lesson, active, created_at, hits) VALUES (?,?,?,?,?,?,?,?)",
                    (team_id, l.agent_id, run_id, l.kind, l.lesson, on, now, hits),
                ).lastrowid
                for l in lessons
            ]
        self._sync_feedback()
        return ids

    def insert_lessons_raw(self, items: list[dict]) -> None:
        """knowledge/ 에서 가져온 교훈을 그대로 넣는다 (작성 시각·켜짐 여부 보존, 동기화는 부르지 않음)."""
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "INSERT INTO lessons (team_id, agent_id, run_id, kind, lesson, active, created_at, hits, active_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                [(i["team_id"], i["agent_id"], i.get("run_id") or None, i["kind"], i["lesson"], int(i.get("active", True)),
                  i["created_at"], int(i.get("hits", 1)), i.get("active_at")) for i in items],
            )

    def list_lessons(self, team_id: str, agent_id: str | None = None) -> list[dict]:
        ids = self._team_ids(team_id)
        if agent_id:
            rows = self._execute(
                f"SELECT * FROM lessons WHERE {self._in(ids)} AND agent_id=? ORDER BY id DESC", (*ids, agent_id)
            )
        else:
            rows = self._execute(f"SELECT * FROM lessons WHERE {self._in(ids)} ORDER BY id DESC", ids)
        return [dict(r) for r in rows]

    def lesson_counts(self, team_id: str) -> dict[str, int]:
        ids = self._team_ids(team_id)
        rows = self._execute(
            f"SELECT agent_id, COUNT(*) AS n FROM lessons WHERE {self._in(ids)} AND active=1 GROUP BY agent_id", ids
        )
        return {r["agent_id"]: r["n"] for r in rows}

    def update_lesson(self, lesson_id: int, lesson: str | None = None, active: bool | None = None,
                      agent_id: str | None = None, promoted_to: str | None = None) -> None:
        """agent_id: 교훈을 받을 팀원 바꾸기 — 조직도가 바뀌어 지금 없는 팀원 id 로 남은 교훈을 옮길 때 (화면에서 사용자가 고름).
        promoted_to: 고정 규칙으로 올린 곳 기록 (core/feedback.py promote_lesson)."""
        if lesson is not None:
            self._execute("UPDATE lessons SET lesson=? WHERE id=?", (lesson, lesson_id))
        if active is not None:  # 실제로 바뀔 때만 '바꾼 시각'을 남긴다 — 다른 PC 와 다를 때 나중에 바꾼 쪽을 따르는 근거
            self._execute("UPDATE lessons SET active=?, active_at=? WHERE id=? AND active<>?",
                          (int(active), _now(), lesson_id, int(active)))
        if agent_id is not None:
            self._execute("UPDATE lessons SET agent_id=? WHERE id=?", (agent_id, lesson_id))
        if promoted_to is not None:
            self._execute("UPDATE lessons SET promoted_to=? WHERE id=?", (promoted_to, lesson_id))
        self._sync_feedback()

    def delete_lesson(self, lesson_id: int) -> None:
        self._execute("DELETE FROM lessons WHERE id=?", (lesson_id,))
        self._sync_feedback()

    # ─── 사용량·비용 (core/usage.py 가 호출마다 record_usage 로 넘긴다) ───────────

    def record_usage(self, event) -> None:
        """호출 1건 기록 + 처음 본 API 키면 키 목록에 추가 (마지막 사용 시각 갱신)."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO usage (ts, provider, model, key_id, input_tokens, output_tokens, cached_tokens, calls, "
                "cost_usd, team_id, run_id, purpose, agent_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (event.ts, event.provider, event.model, event.key_id, event.input_tokens, event.output_tokens,
                 event.cached_tokens, event.calls, event.cost_usd, event.team_id, event.run_id, event.purpose,
                 getattr(event, "agent_id", "")),
            )
            conn.execute(
                "INSERT INTO api_keys (key_id, provider, masked, first_seen, last_seen) VALUES (?,?,?,?,?) "
                "ON CONFLICT(key_id) DO UPDATE SET last_seen=excluded.last_seen",
                (event.key_id, event.provider, event.key_masked, event.ts, event.ts),
            )

    def usage_summary(self, since: float | None = None, key_id: str | None = None) -> list[dict]:
        """(키 · provider · 모델)별 합계 — 호출 수·토큰·추정 비용. 비용이 NULL(가격 미등록)인 행은 priced_calls 로 구분."""
        where, params = [], []
        if since is not None:
            where.append("ts >= ?")
            params.append(since)
        if key_id is not None:
            where.append("key_id = ?")
            params.append(key_id)
        sql = (
            "SELECT key_id, provider, model, SUM(calls) AS calls, SUM(input_tokens) AS input_tokens, "
            "SUM(output_tokens) AS output_tokens, SUM(cached_tokens) AS cached_tokens, SUM(cost_usd) AS cost_usd, "
            "SUM(CASE WHEN cost_usd IS NULL THEN calls ELSE 0 END) AS unpriced_calls, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
            "FROM usage" + (" WHERE " + " AND ".join(where) if where else "")
            + " GROUP BY key_id, provider, model ORDER BY cost_usd DESC, calls DESC"
        )
        return [dict(r) for r in self._execute(sql, tuple(params))]

    def usage_by_agent(self, team_id: str, since: float | None = None) -> dict[str, list[dict]]:
        """팀원별 사용량 {에이전트 id: [{provider, model, calls, tokens, cost_usd}…]} (호출 많은 순) — 화면 '🎛 팀원 모델 선택'."""
        ids = self._team_ids(team_id)
        sql = ("SELECT agent_id, provider, model, SUM(calls) AS calls, SUM(input_tokens + output_tokens) AS tokens, "
               f"SUM(cost_usd) AS cost_usd FROM usage WHERE {self._in(ids)} AND agent_id != ''"
               + (" AND ts >= ?" if since is not None else "")
               + " GROUP BY agent_id, provider, model ORDER BY calls DESC")
        out: dict[str, list[dict]] = {}
        for r in self._execute(sql, (*ids, since) if since is not None else ids):
            row = dict(r)
            out.setdefault(row.pop("agent_id"), []).append(row)
        return out

    def usage_by_team(self, since: float | None = None) -> dict[str, dict]:
        """팀별 합계 {팀 id: {calls, cost_usd}} — 🏢 빌딩의 층별 비용 미터. 옛 팀 id 는 그대로 (나누기는 화면이 정한다)."""
        sql = ("SELECT team_id, SUM(calls) AS calls, SUM(cost_usd) AS cost_usd FROM usage WHERE team_id != ''"
               + (" AND ts >= ?" if since is not None else "") + " GROUP BY team_id")
        return {r["team_id"]: {"calls": r["calls"] or 0, "cost_usd": r["cost_usd"] or 0.0}
                for r in self._execute(sql, (since,) if since is not None else ())}

    def usage_daily(self, since: float | None = None) -> list[dict]:
        """날짜별 추정 비용·토큰 (현지 시각 기준)."""
        sql = ("SELECT date(ts, 'unixepoch', 'localtime') AS day, SUM(cost_usd) AS cost_usd, "
               "SUM(input_tokens + output_tokens) AS tokens, SUM(calls) AS calls FROM usage"
               + (" WHERE ts >= ?" if since is not None else "") + " GROUP BY day ORDER BY day")
        return [dict(r) for r in self._execute(sql, (since,) if since is not None else ())]

    def api_keys(self) -> list[dict]:
        return [dict(r) for r in self._execute("SELECT * FROM api_keys ORDER BY last_seen DESC")]

    def set_key_label(self, key_id: str, label: str) -> None:
        self._execute("UPDATE api_keys SET label=? WHERE key_id=?", (label.strip(), key_id))

    def remember_key(self, key_id: str, provider: str, masked: str) -> None:
        """지금 .env 에 있는 키를 (아직 호출 전이어도) 목록에 올려 이름을 미리 붙일 수 있게 한다."""
        now = __import__("time").time()
        self._execute(
            "INSERT INTO api_keys (key_id, provider, masked, first_seen, last_seen) VALUES (?,?,?,?,?) "
            "ON CONFLICT(key_id) DO NOTHING",
            (key_id, provider, masked, now, now),
        )

    def price_overrides(self) -> dict[str, dict]:
        rows = self._execute("SELECT * FROM price_overrides")
        return {r["model"]: {k: r[k] for k in ("input", "output", "cached_input") if r[k] is not None} for r in rows}

    def set_price_override(self, model: str, input_price: float, output_price: float, cached_input: float | None = None) -> None:
        self._execute(
            "INSERT INTO price_overrides (model, input, output, cached_input) VALUES (?,?,?,?) "
            "ON CONFLICT(model) DO UPDATE SET input=excluded.input, output=excluded.output, cached_input=excluded.cached_input",
            (model, input_price, output_price, cached_input),
        )

    def clear_price_override(self, model: str) -> None:
        self._execute("DELETE FROM price_overrides WHERE model=?", (model,))

    def reprice_unpriced(self, estimate) -> int:
        """가격이 없어 비용이 비어 있던 기록을 지금 가격표로 다시 계산 (가격을 새로 넣은 뒤). 고친 행 수."""
        rows = self._execute("SELECT id, ts, provider, model, input_tokens, output_tokens, cached_tokens, calls "
                             "FROM usage WHERE cost_usd IS NULL")
        fixed = 0
        with closing(self._connect()) as conn, conn:
            for r in rows:
                day = __import__("time").strftime("%Y-%m-%d", __import__("time").localtime(r["ts"]))
                cost = estimate(r["provider"], r["model"], r["input_tokens"], r["output_tokens"], r["cached_tokens"],
                                r["calls"], day=day)
                if cost is not None:
                    conn.execute("UPDATE usage SET cost_usd=? WHERE id=?", (cost, r["id"]))
                    fixed += 1
        return fixed
