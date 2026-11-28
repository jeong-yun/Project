"""IT 개념 카탈로그 (GitHub jeong-yun/CS 저장소의 Term/Every_day) 읽기·쓰기.

카탈로그 구조 (Term/Every_day/)
  README.md                                          작성 조건 (분류·태그·형식 규칙)
  0. Summary.md                                      요약 (분류별 로드맵 + 한 줄 요약 표)
  Cloud & Infrastructure(클라우드 및 인프라)_Term.txt   분류 1
  Artificial Intelligence - App(AI 앱 적용 가능)_Term.txt                    분류 2-1 (LLM 앱이 코드로 바로 적용)
  Artificial Intelligence - Model(AI 앱 적용 불가, 모델·학습·GPU)_Term.txt   분류 2-2 (모델 구조·서빙·학습 — 모델 선택으로만)
  Security & Trust(보안 및 신뢰성)_Term.txt             분류 3
  basic_Term.txt                                     기초 용어 (`용어: 한 줄 정의`)
  old_term.txt                                       통합·삭제되어 빠진 항목 보관소

항목(Entry) = 제목 줄 `[태그]한글명(English) (작성일: YY.MM.DD)(수정일: …)` + 다음 제목 전까지의 본문.
파일 안에서는 최신 항목이 위에 온다 → 새 항목은 파일 맨 위에 넣는다.

개념 편집 팀 화면(concept_ui.py)은 여기 함수로
  관련 기존 항목 찾기(find_related) → LLM 팀 검토 → 사람 승인 → 반영(apply_plan) → 커밋·푸시(git_commit / git_sync_push — GitHub 가 앞서 있으면 자동 rebase)
를 한다. 반영은 로컬 파일만 바꾸고, 푸시는 사람이 버튼을 눌러야 한다.
"""

import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

CATEGORY_FILES = {
    "Cloud": "Cloud & Infrastructure(클라우드 및 인프라)_Term.txt",
    "AI-App": "Artificial Intelligence - App(AI 앱 적용 가능)_Term.txt",
    "AI-Model": "Artificial Intelligence - Model(AI 앱 적용 불가, 모델·학습·GPU)_Term.txt",
    "Security": "Security & Trust(보안 및 신뢰성)_Term.txt",
}
CATEGORY_TITLES = {  # 0. Summary.md 의 분류 제목
    "Cloud": "### 1. Cloud & Infrastructure(클라우드 및 인프라)",
    "AI-App": "### 2-1. Artificial Intelligence - App(AI 앱 적용 가능)",
    "AI-Model": "### 2-2. Artificial Intelligence - Model(AI 앱 적용 불가, 모델·학습·GPU)",
    "Security": "### 3. Security & Trust(보안 및 신뢰성)",
}
AI_CATEGORIES = ("AI-App", "AI-Model")
# 2026-11-09 AI 파일을 둘로 나누기 전의 분류 — 옛 카탈로그(나누기 전 CS)도 읽고 고칠 수 있게, 옛 결과의 category "AI" 도 받는다
LEGACY_FILES = {"AI": "Artificial Intelligence(AI 지능 및 시스템)_Term.txt"}
LEGACY_TITLES = {"AI": "### 2. Artificial Intelligence(AI 지능 및 시스템)"}
BASIC_FILE, OLD_FILE, README_FILE, SUMMARY_FILE = "basic_Term.txt", "old_term.txt", "README.md", "0. Summary.md"
TAGS = ("Privacy", "AI-Sec", "Perf", "Gov")
TABLE_HEADER = "## 🛠️ 핵심 개념 한 줄 요약"

HEADER = re.compile(r"^\s*(?:\[(?P<tag>[^\]]+)\])?\s*(?P<name>.+?)\s*\((?:작성일|수정일)\s*:?\s*(?P<created>[^)]*)\)(?P<rest>.*)$")
UPDATED = re.compile(r"수정일\s*:?\s*([^)]*)\)")


@dataclass
class Entry:
    category: str  # Cloud | AI-App | AI-Model | Security (나누기 전 카탈로그는 AI)
    header: str  # 제목 줄 원문
    body: str  # 제목 다음 줄부터 (끝 공백 줄 제외)
    tag: str = ""
    name: str = ""  # 한글명(English) — 태그·날짜 제외

    @property
    def text(self) -> str:
        return f"{self.header}\n{self.body}".rstrip()

    @property
    def key(self) -> str:
        """비교용 이름 (공백·대소문자 무시)."""
        return normalize(self.name)

    def section(self, number: int) -> str:
        """본문의 'n. …' 절 내용 (없으면 빈 문자열)."""
        match = re.search(rf"^{number}\.\s.*?(?=^\d\.\s|\Z)", self.body, flags=re.MULTILINE | re.DOTALL)
        return match.group(0).strip() if match else ""


def normalize(text: str) -> str:
    return re.sub(r"[\s·\-_/]+", "", text).lower()


def is_header(line: str) -> bool:
    """항목 제목 줄인가 — 들여쓰지 않은(또는 공백 1칸) 줄에 '(작성일' 또는 '(수정일' 이 있음.

    초기 항목 중에는 작성일 없이 '(수정일: …)' 만 단 제목도 있다 (예: 자가 치유 보안 인프라).
    본문 불릿(' - ', '○')과 절 번호 줄('1. 개념 …')은 제외.
    """
    stripped = line.lstrip()
    return (
        ("(작성일" in line or "(수정일" in line)
        and not stripped.startswith(("-", "○", "①", "·", "*", "|"))
        and not re.match(r"\d+[.)]", stripped)
        and len(line) - len(stripped) <= 1
    )


def parse_header(line: str) -> tuple[str, str]:
    m = HEADER.match(line)
    if not m:
        return "", line.strip()
    return (m.group("tag") or "").strip(), m.group("name").strip()


def parse_entries(text: str, category: str) -> list[Entry]:
    entries: list[Entry] = []
    lines = text.replace("\r\n", "\n").split("\n")
    starts = [i for i, line in enumerate(lines) if is_header(line)]
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        tag, name = parse_header(lines[start])
        body = "\n".join(lines[start + 1 : end]).rstrip()
        entries.append(Entry(category=category, header=lines[start].strip(), body=body, tag=tag, name=name))
    return entries


@dataclass
class Catalog:
    root: Path  # .../CS/Term/Every_day
    entries: list[Entry] = field(default_factory=list)

    @classmethod
    def load(cls, root: Path) -> "Catalog":
        cat = cls(Path(root))
        for category, filename in {**CATEGORY_FILES, **LEGACY_FILES}.items():
            path = cat.root / filename
            if path.exists():
                cat.entries += parse_entries(path.read_text(encoding="utf-8"), category)
        return cat

    @property
    def legacy(self) -> bool:
        """AI 를 두 파일로 나누기 전 카탈로그인가 (옛 AI 파일에 항목이 있음)."""
        return any(e.category in LEGACY_FILES for e in self.entries)

    def by_category(self, category: str) -> list[Entry]:
        return [e for e in self.entries if e.category == category]

    def find(self, name: str) -> Entry | None:
        """이름(한글명(English) 또는 그 일부)으로 항목 찾기 — 정확히 같은 이름 우선."""
        key = normalize(name)
        exact = [e for e in self.entries if e.key == key]
        if exact:
            return exact[0]
        partial = [e for e in self.entries if key and (key in e.key or e.key in key)]
        return partial[0] if len(partial) == 1 else None

    def basic_terms(self) -> list[str]:
        path = self.root / BASIC_FILE
        return [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


# ─── 관련 항목 찾기 (LLM 없이 — 비용·환각 없음) ────────────────────────────

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-\.]+|[가-힣]{2,}")
STOP = {"기반", "및", "최적화", "아키텍처", "모델", "기술", "시스템", "the", "and", "based", "for", "of", "with", "optimization", "architecture", "large", "model", "models"}


def tokens(text: str) -> set[str]:
    return {t.lower() for t in TOKEN.findall(text) if t.lower() not in STOP}


@lru_cache(maxsize=4096)
def _name_tokens(name: str) -> frozenset[str]:
    """항목 이름의 단어 — 이름은 잘 안 바뀌므로 기억해 둔다 (입력할 때마다 카탈로그 전체 이름을 다시 쪼개지 않게)."""
    return frozenset(tokens(name))


def acronyms(text: str) -> set[str]:
    """괄호 속 약어 (예: 'Process Reward Models, PRMs' → prms, prm)."""
    out = set()
    for a in re.findall(r"\b[A-Z][A-Za-z0-9\-]{1,9}\b", text):
        if sum(c.isupper() for c in a) >= 2:
            out |= {a.lower(), a.lower().rstrip("s")}
    return out


def find_related(catalog: Catalog, name: str, draft: str = "", limit: int = 6, min_score: float = 3.0) -> list[tuple[Entry, float]]:
    """새 개념과 관련 있어 보이는 기존 항목 (LLM 없이 — 비용·환각 없음).

    점수 = 이름 단어 겹침(드문 단어일수록 큰 가중치, IDF) + 약어 일치 + 본문에 약어 등장 + 초안의 핵심 단어.
    'dynamic·policy·sampling' 처럼 여러 항목 이름에 흔한 단어는 가중치가 작아 엉뚱한 추천이 줄어든다.
    """
    import math

    if not name.strip() and not draft.strip():  # 입력이 비어 있으면 점수가 모두 0 → 계산 없이 (화면을 그릴 때마다 불림)
        return []
    names = [_name_tokens(e.name) for e in catalog.entries]
    df: dict[str, int] = {}
    for toks in names:
        for t in toks:
            df[t] = df.get(t, 0) + 1
    n = max(len(names), 1)

    def idf(t: str) -> float:
        return math.log((n + 1) / (df.get(t, 0) + 1)) + 0.1

    name_tokens, name_acr = tokens(name), acronyms(name)
    draft_tokens, draft_acr = tokens(draft[:4000]), acronyms(draft[:4000]) - acronyms(name)
    scored = []
    for e, e_name_tokens in zip(catalog.entries, names):
        e_acr = acronyms(e.name)
        missing_acr = name_acr - e_acr  # 비어 있으면 본문 단어를 볼 필요가 없다 (본문 토큰화가 가장 비쌈)
        score = 2.0 * sum(idf(t) for t in name_tokens & e_name_tokens)
        score += 6.0 * len(name_acr & e_acr) + (2.0 * len(missing_acr & tokens(e.body[:3000])) if missing_acr else 0.0)
        score += 0.5 * sum(idf(t) for t in draft_tokens & e_name_tokens) + 4.0 * len(draft_acr & e_acr)
        if normalize(name) and normalize(name) in e.key:
            score += 10
        if score >= min_score:
            scored.append((e, round(score, 2)))
    scored.sort(key=lambda x: -x[1])
    if scored:  # 1등과 점수 차이가 큰 약한 후보(흔한 단어 하나만 겹침)는 뺀다
        scored = [x for x in scored if x[1] >= 0.4 * scored[0][1]]
    return scored[:limit]


# ─── 기존 개념인가? (추가 / 수정 자동 판정) ─────────────────────────────


def name_keys(name: str) -> set[str]:
    """개념 이름의 비교용 열쇠 — 전체 이름, 한글명, 괄호 속 영문명·약어를 각각 (공백·기호 무시, 영문 복수형 s 제거).

    'RAG' 같은 약어는 괄호 안에 단독으로 있을 때만 열쇠가 된다 → '에이전틱 RAG' 가 'RAG' 로 오인되지 않음.
    """
    keys = {normalize(name), normalize(name.split("(")[0])}
    for part in re.findall(r"\(([^()]*)\)", name):
        keys |= {normalize(x) for x in re.split(r"[,/:]|\s-\s|·", part)}
    keys |= {k[:-1] for k in keys if re.fullmatch(r"[a-z0-9\-]{4,}s", k)}
    return {k for k in keys if len(k) >= 3}


@dataclass
class ExistingMatch:
    entry: Entry  # 수정할 항목 (하위 개념이면 그것을 품은 부모 항목)
    kind: str  # "항목" = 독립 항목으로 있음 / "하위" = 다른 항목의 7.변형·확장 상세 안에 있음
    detail: str = ""  # 하위 개념이면 그 소절 제목


SUBTITLE = re.compile(r"^\s*(?:-\s*)?(?:\d+\)\s*)?(.+?)(?:\s+—.*|:.*)?$")


def find_existing(catalog: Catalog, name: str) -> list[ExistingMatch]:
    """새로 쓰려는 개념이 카탈로그에 이미 있는지 — 있으면 '수정', 없으면 '추가'.

    1) 독립 항목의 이름(한글·영문·약어)이 같으면 그 항목
    2) 없으면 다른 항목의 '7. 변형·확장 상세' 소절 제목에 있는지 (통합으로 편입된 개념) → 그 부모 항목
    """
    keys = name_keys(name)
    if not keys:
        return []
    direct = [ExistingMatch(e, "항목") for e in catalog.entries if keys & name_keys(e.name)]
    if direct:
        return direct
    found = []
    for e in catalog.entries:
        section = re.search(r"^\s?\d\.\s*(?:변형|확장|상세).*?(?=^\s?(?:\d\.\s|참고)|\Z)", e.body, flags=re.MULTILINE | re.DOTALL)
        if not section:
            continue
        for line in section.group(0).splitlines()[1:]:
            m = SUBTITLE.match(line)
            if m and not line.lstrip().startswith(("○", "●", "·")) and keys & name_keys(m.group(1)):
                found.append(ExistingMatch(e, "하위", m.group(1).strip()))
                break
    return found


def keep_dates(new_header: str, old_header: str) -> str:
    """수정본 제목 줄의 날짜 부분을 기존 항목의 것(작성일·수정일 이력)으로 되돌린다 — 모델이 작성일을 오늘로 바꿔 써도 보존."""
    old = re.search(r"\((?:작성일|수정일)", old_header)
    if not old:
        return new_header
    new = re.search(r"\((?:작성일|수정일)", new_header)
    prefix = (new_header[: new.start()] if new else new_header).rstrip()
    return f"{prefix} {old_header[old.start():].strip()}"


def mentions(catalog: Catalog, entry: Entry) -> list[Entry]:
    """다른 항목 본문에서 이 항목을 언급하는 곳 (삭제·이관 시 같이 고쳐야 할 후보)."""
    keys = {k for k in acronyms(entry.name)} | {entry.name.split("(")[0].strip().lower()}
    keys = {k for k in keys if len(k) >= 3}
    return [e for e in catalog.entries if e is not entry and any(k in e.body.lower() for k in keys)]


# ─── 반영 (적용 계획 → 파일 수정) ────────────────────────────────────────


@dataclass
class Change:
    path: str
    action: str  # 추가 | 교체 | 삭제 | 이관 | 요약 | 기초 용어
    detail: str


def today_label(d: date | None = None) -> str:
    d = d or date.today()
    return f"{d:%y.%m.%d}"


def with_updated_date(header: str, d: date | None = None) -> str:
    """제목 줄에 수정일 추가 — '(수정일: a, b)' 가 있으면 끝에 덧붙이고 없으면 새로 단다."""
    label = today_label(d)
    if label in header:
        return header
    match = UPDATED.search(header)
    if match and re.search(rf"(^|[,\s]){re.escape(label[3:])}\s*$", match.group(1).strip()):
        return header  # 같은 해의 짧은 표기(10.20)로 이미 들어 있음
    if match:
        return header[: match.end(1)] + f", {label[3:] if match.group(1).strip()[:2] == label[:2] else label}" + header[match.end(1):]
    return f"{header}(수정일: {label})"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n") if path.exists() else ""


def _write(path: Path, text: str) -> None:
    path.write_text(text.rstrip("\n") + "\n", encoding="utf-8")


def remove_entry(text: str, entry: Entry) -> str:
    """파일 텍스트에서 항목 하나(제목~다음 제목 전)를 지운다."""
    entries = parse_entries(text, entry.category)
    kept = [e.text for e in entries if not (e.header == entry.header)]
    return "\n\n".join(kept)


def replace_entry(text: str, entry: Entry, new_text: str) -> str:
    entries = parse_entries(text, entry.category)
    return "\n\n".join(new_text.strip() if e.header == entry.header else e.text for e in entries)


def prepend_entry(text: str, new_text: str) -> str:
    return new_text.strip() + ("\n\n" + text.strip() if text.strip() else "")


def summary_bullet(plan: dict) -> str:
    s = plan.get("summary") or {}
    tag = f"[{plan['tag']}]" if plan.get("tag") else ""
    return f"* **{tag}{s.get('name') or plan['title']}:** {s.get('one_line', '').strip()}"


def summary_row(plan: dict) -> str:
    s = plan.get("summary") or {}
    return f"| **{s.get('name') or plan['title']}** | {s.get('keywords', '')} | {s.get('one_line', '').strip()} |"



def update_summary(text: str, plan: dict, removed: list[Entry]) -> str:
    """0. Summary.md — 로드맵 불릿과 한 줄 요약 표 행을 추가·교체·삭제한다."""
    lines = text.split("\n")
    # 지울 요약 줄 = 흡수·삭제된 항목 + 수정 대상 항목. 요약 줄의 영문명과 항목 이름을 name_keys 로 비교한다
    # (예: 요약 'Muon(MomentUm Orthogonalized…)' ↔ 항목 '뮤온 옵티마이저(Muon: MomentUm …)' — 'muon' 이 겹침)
    drop_keys: set[str] = set()
    for e in removed:
        drop_keys |= name_keys(e.name)
    if plan.get("action") in ("update", "delete") and plan.get("target"):
        drop_keys |= name_keys(str(plan["target"]))
        if plan.get("action") == "update" and (plan.get("summary") or {}).get("name"):
            drop_keys |= name_keys(plan["summary"]["name"])  # 같은 이름으로 이미 있는 요약도 교체

    def mentions_dropped(line: str) -> bool:
        m = re.match(r"^\* \*\*(?:\[[^\]]+\])?(.+?):\*\*", line) or re.match(r"^\| \*\*(.+?)\*\* \|", line)
        return bool(m) and bool(name_keys(m.group(1)) & drop_keys)

    # 지운 자리를 기억해 두었다가 수정본 요약을 같은 자리에 넣는다 (없으면 분류 섹션·표의 끝)
    bullet_at = row_at = None
    kept = []
    for line in lines:
        if mentions_dropped(line):
            if line.startswith("* ") and bullet_at is None:
                bullet_at = len(kept)
            elif line.startswith("|") and row_at is None:
                row_at = len(kept)
            continue
        kept.append(line)
    lines = kept
    if plan.get("action") in ("add", "update") and plan.get("summary"):
        heading = {**CATEGORY_TITLES, **LEGACY_TITLES}.get(plan["category"], "")
        section = lines.index(heading) if heading in lines else None
        end = None
        if section is not None:
            end = section + 1
            while end < len(lines) and lines[end].startswith("* "):
                end += 1
        # 이전 자리가 같은 분류 섹션 안이면 그 자리, 아니면(분류 이동 등) 섹션 끝
        if bullet_at is not None and section is not None and section < bullet_at <= end:
            lines.insert(bullet_at, summary_bullet(plan))
            row_at = row_at + 1 if row_at is not None and row_at >= bullet_at else row_at
        elif end is not None:
            lines.insert(end, summary_bullet(plan))
            row_at = row_at + 1 if row_at is not None and row_at >= end else row_at
        if row_at is not None:
            lines.insert(row_at, summary_row(plan))
        elif TABLE_HEADER in lines:
            i = lines.index(TABLE_HEADER) + 1
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            lines.insert(i, summary_row(plan))
    return "\n".join(lines)


def add_basic_terms(text: str, terms: list[dict]) -> tuple[str, list[str]]:
    existing = {normalize(l.split(":")[0]) for l in text.splitlines() if ":" in l}
    added = []
    for t in terms:
        term, definition = str(t.get("term", "")).strip(), str(t.get("definition", "")).strip()
        if term and definition and normalize(term) not in existing:
            added.append(f"{term}: {definition}")
            existing.add(normalize(term))
    if not added:
        return text, []
    return text.rstrip("\n") + "\n" + "\n".join(added), added


def file_of(category: str) -> str:
    return {**CATEGORY_FILES, **LEGACY_FILES}[category]


def resolve_category(category: str | None, target: Entry | None, legacy: bool = False) -> str | None:
    """옛 결과의 category "AI" → 나눈 카탈로그에서는 수정 대상 항목이 있는 AI 파일의 분류 (새 항목이면 정할 수 없어 None).
    나누기 전 카탈로그(legacy)에서는 그대로 "AI"."""
    if category not in LEGACY_FILES or legacy:
        return category
    return target.category if target is not None and target.category in AI_CATEGORIES else None


def apply_plan(catalog: Catalog, plan: dict, final_entry: str, d: date | None = None) -> list[Change]:
    """승인된 결과를 카탈로그 파일에 반영한다 (로컬 파일만 — 커밋·푸시는 따로).

    plan = {"action": "add|update|delete", "category": "Cloud|AI-App|AI-Model|Security", "tag": "...", "title": "...",
            "target": "수정·삭제할 기존 항목 이름", "absorb": ["편입·병합되어 빠질 기존 항목 이름", ...],
            "summary": {"name", "keywords", "one_line"}, "basic_terms": [{"term", "definition"}]}
    - update: 대상 항목을 새 본문으로 교체 (분류가 바뀌면 옛 파일에서 빼고 새 파일 맨 위로) — 제목에 수정일 추가
    - delete: 대상 항목을 old_term.txt 맨 위로 옮김
    - absorb: 흡수된 항목을 old_term.txt 로 옮김 (원문 그대로 — 무엇을 통합했는지 추적용)
    """
    root, changes = catalog.root, []
    action, category = plan["action"], plan.get("category")
    old_path = root / OLD_FILE
    old_text = _read(old_path)
    removed: list[Entry] = []

    target = catalog.find(plan["target"]) if plan.get("target") else None
    if action in ("update", "delete") and target is None:
        raise ValueError(f"수정·삭제할 기존 항목을 찾지 못했습니다: {plan.get('target')!r}")

    if action == "delete":
        path = root / file_of(target.category)
        _write(path, remove_entry(_read(path), target))
        old_text = prepend_entry(old_text, target.text)
        removed.append(target)
        changes.append(Change(path.name, "삭제", target.name))
        changes.append(Change(OLD_FILE, "이관", f"{target.name} → old_term"))
    else:
        category = resolve_category(category, target, catalog.legacy)
        if category is None:
            raise ValueError("AI 는 두 파일로 나뉘었습니다 — 적용 계획의 category 를 'AI-App'(LLM 앱에서 바로 적용) 또는 "
                             "'AI-Model'(앱 적용 불가 — 모델·학습·GPU) 로 고쳐 주세요")
        if category not in CATEGORY_FILES and category not in LEGACY_FILES:
            raise ValueError(f"분류는 {list(CATEGORY_FILES)} 중 하나여야 합니다: {category!r}")
        plan = {**plan, "category": category}  # 요약 절 찾기도 실제 분류로
        entry_text = final_entry.strip()
        new_path = root / file_of(category)
        if action == "update":
            first, _, rest = entry_text.partition("\n")
            entry_text = f"{with_updated_date(keep_dates(first, target.header), d)}\n{rest}".rstrip()
            old_file = root / file_of(target.category)
            if target.category == category:
                _write(new_path, replace_entry(_read(new_path), target, entry_text))
                changes.append(Change(new_path.name, "교체", target.name))
            else:  # 분류 이동
                _write(old_file, remove_entry(_read(old_file), target))
                _write(new_path, prepend_entry(_read(new_path), entry_text))
                changes.append(Change(old_file.name, "삭제", f"{target.name} (분류 이동)"))
                changes.append(Change(new_path.name, "추가", f"{target.name} (분류 이동)"))
        else:
            _write(new_path, prepend_entry(_read(new_path), entry_text))
            changes.append(Change(new_path.name, "추가", entry_text.partition("\n")[0]))

    for name in plan.get("absorb") or []:
        entry = Catalog.load(root).find(name)  # 위에서 파일이 바뀌었을 수 있어 다시 읽는다
        if entry is None:
            changes.append(Change(OLD_FILE, "건너뜀", f"흡수 대상 '{name}' 을 찾지 못함"))
            continue
        path = root / file_of(entry.category)
        _write(path, remove_entry(_read(path), entry))
        old_text = prepend_entry(old_text, entry.text)
        removed.append(entry)
        changes.append(Change(path.name, "삭제", f"{entry.name} (통합)"))
        changes.append(Change(OLD_FILE, "이관", f"{entry.name} → old_term"))
    if removed:
        _write(old_path, old_text)

    summary_path = root / SUMMARY_FILE
    if summary_path.exists():
        plan_for_summary = {**plan, "target": target.name if target else None}
        new_summary = update_summary(_read(summary_path), plan_for_summary, removed)
        if new_summary != _read(summary_path):
            _write(summary_path, new_summary)
            changes.append(Change(SUMMARY_FILE, "요약", "로드맵·한 줄 요약 갱신"))

    if plan.get("basic_terms"):
        basic_path = root / BASIC_FILE
        new_text, added = add_basic_terms(_read(basic_path), plan["basic_terms"])
        if added:
            _write(basic_path, new_text)
            changes.append(Change(BASIC_FILE, "기초 용어", ", ".join(a.split(":")[0] for a in added)))
    return changes


# ─── git (CS 저장소) ────────────────────────────────────────────────────


# 카탈로그 폴더의 내용은 원격(GitHub)에서 받아 온다. git 은 시작 폴더가 git 폴더 모양(HEAD·objects·refs·config)이면
# 그 폴더를 저장소로 보고 그 안의 config 를 쓴다 → .git 으로 찾은 저장소만 쓰게 한다 (git 2.38 부터, 옛 git 은 무시).
GIT = ("git", "-c", "safe.bareRepository=explicit")


def repo_root(path: Path) -> Path | None:
    """path 가 들어 있는 git 저장소의 최상위 폴더 — path 자신이나 그 위 폴더이고 .git 이 있을 때만, 아니면 None.

    .git 은 git 이 추적하지 않아 받아 온 파일로는 생기지 않는다 — git 이 다른 폴더를 출력해도(옛 git) 여기서 걸러 낸다."""
    try:
        out = subprocess.run([*GIT, "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    top = Path(out.stdout.strip())
    return top if Path(path).resolve().is_relative_to(top.resolve()) and (top / ".git").exists() else None


def git(repo: Path, *args: str, timeout: int = 60, env: dict | None = None) -> tuple[bool, str]:
    try:
        out = subprocess.run([*GIT, "-c", "core.quotepath=false", *args], cwd=repo, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=timeout,
                             env={**os.environ, **env} if env else None)
    except subprocess.TimeoutExpired:
        return False, f"git {args[0]} 시간 초과 ({timeout}초)"
    return out.returncode == 0, (out.stdout + out.stderr).strip()


def git_status(repo: Path, subdir: str) -> str:
    return git(repo, "status", "--short", "--", subdir)[1]


def git_diff(repo: Path, subdir: str) -> str:
    return git(repo, "diff", "--", subdir)[1]


def pending_commit_message(diff: str) -> str:
    """커밋 안 된 변경의 커밋 메시지 — git diff 에서 더해지거나 빠진 항목 제목 줄로 'Term: 이름 추가/수정/삭제 (외 N개)'.

    같은 이름이 빠지고 더해졌으면 수정. 요약(0. Summary.md)의 '* **…:**' 줄·본문 줄은 제목이 아니라 세지 않는다.
    old_term.txt 에 더해진 항목은 옮겨 온 것(삭제·통합)이라 '빠짐'으로 센다 — 삭제가 '수정'으로 적히지 않게.
    """
    signs: dict[str, set[str]] = {}  # 이름 → {'+', '-'} (나온 순서 유지)
    moved = False  # 지금 읽는 파일이 old_term.txt 인가
    for line in diff.splitlines():
        if line.startswith("+++ "):
            moved = line.rstrip().endswith(OLD_FILE)
        elif line[:1] in ("+", "-") and not line.startswith("---") and is_header(line[1:]):
            signs.setdefault(parse_header(line[1:])[1], set()).add("-" if moved else line[0])
    if not signs:
        return "Term: 카탈로그 변경 반영"
    name, seen = next(iter(signs.items()))
    action = "수정" if len(seen) == 2 else "추가" if "+" in seen else "삭제"
    return f"Term: {name} {action}" + (f" 외 {len(signs) - 1}개" if len(signs) > 1 else "")


def git_commit(repo: Path, subdir: str, message: str) -> tuple[bool, str]:
    """카탈로그 폴더(subdir)만 커밋한다 — 폴더 안은 새 파일까지 모두, 폴더 밖에서 미리 `git add` 해 둔 파일은 넣지 않는다
    (화면의 '커밋 안 된 변경' 목록은 폴더 안만 보여 주므로, 목록에 없는 파일이 GitHub 에 올라가지 않게)."""
    ok, log = git(repo, "add", "--", subdir)
    if not ok:
        return ok, log
    return git(repo, "commit", "-m", message, "--", subdir)


def git_push(repo: Path) -> tuple[bool, str]:
    return git(repo, "push", timeout=120)


def git_fetch(repo: Path, quiet: bool = False) -> tuple[bool, str]:
    """GitHub 의 최신 커밋 정보를 받아 온다 (작업 폴더·브랜치는 그대로).
    quiet: 사이드바처럼 사람이 누르지 않은 호출 — 비밀번호를 묻느라 멈추지 않게 터미널 질문을 끈다."""
    return git(repo, "fetch", "origin", timeout=30 if quiet else 120,
               env={"GIT_TERMINAL_PROMPT": "0"} if quiet else None)


def ahead_behind(repo: Path) -> tuple[int, int]:
    """(이 PC 에만 있는 커밋 수, GitHub 에만 있는 커밋 수) — 마지막 fetch 기준. 원격 추적 브랜치가 없으면 (-1, -1)."""
    ok, out = git(repo, "rev-list", "--left-right", "--count", "HEAD...@{u}")
    parts = out.split()
    if not ok or len(parts) != 2 or not all(p.isdigit() for p in parts):
        return -1, -1
    return int(parts[0]), int(parts[1])


@dataclass
class SyncResult:
    """fetch → (뒤처졌으면) rebase 결과. 실패하면 작업 폴더는 합치기 전 그대로 둔다."""
    ok: bool
    message: str  # 사람에게 보여 줄 설명
    integrated: int = 0  # 자동 rebase 로 합친 GitHub 커밋 수
    conflicts: list[str] = field(default_factory=list)  # 충돌한 파일 (저장소 기준 경로)
    log: str = ""  # git 출력


def _rebase(repo: Path, behind: int) -> SyncResult | None:
    """내 커밋을 GitHub 커밋 위로 다시 쌓기. 성공하면 None, 충돌하면 rebase --abort 로 되돌리고 실패 결과."""
    ok, log = git(repo, "rebase", "@{u}", timeout=120)
    if ok:
        return None
    conflicts = git(repo, "diff", "--name-only", "--diff-filter=U")[1].splitlines()
    aborted, abort_log = git(repo, "rebase", "--abort")
    where = ", ".join(f"`{c}`" for c in conflicts) or "(파일 확인 불가 — git 출력 참고)"
    msg = (f"GitHub 에 이 PC 에 없는 커밋 {behind}개가 있어 자동으로 합치려 했지만, 같은 부분을 양쪽에서 고쳐 충돌했습니다: "
           f"{where}\n\n푸시하지 않았고, 작업 폴더는 합치기 전 그대로 되돌려 두었습니다 (내 커밋도 그대로).\n\n"
           "해결 방법: CS 폴더의 터미널에서 `git pull --rebase` → 충돌 표시(`<<<<<<<`)가 있는 부분을 직접 고치고 "
           "`git add <파일>` → `git rebase --continue` → 다시 푸시.\n"
           "같은 일을 줄이려면 GitHub 웹에서 고친 뒤에는 사이드바의 '⬇️ 최신 받기'를 먼저 누르고 작업하세요.")
    if not aborted:
        msg += f"\n\n⚠️ 되돌리기(git rebase --abort)도 실패했습니다 — 터미널에서 `git status` 로 확인해 주세요: {abort_log}"
    return SyncResult(False, msg, conflicts=conflicts, log=log)


def git_sync(repo: Path, root: Path | None = None) -> SyncResult:
    """GitHub 에 이 PC 에 없는 커밋이 있으면 받아서 내 커밋을 그 위로 다시 쌓는다 (= git pull --rebase).

    GitHub 웹에서 직접 고친 뒤 이 PC 에서 커밋하면 그냥 푸시는 'non-fast-forward' 로 거절된다. 그래서
      fetch → 앞섬·뒤처짐 확인 → (내 커밋 없음) 앞으로 당기기 / (양쪽 다 있음) rebase @{u}
      → (root 가 있으면) 카탈로그를 다시 읽어 깨지지 않았는지 확인
    충돌하면 rebase --abort 로 되돌려 작업 폴더를 깨끗이 두고, 어느 파일이 충돌했는지 알려 준다.
    사이드바 '⬇️ 최신 받기'와 푸시 전 단계가 함께 쓴다."""
    ok, log = git_fetch(repo)
    if not ok:
        return SyncResult(False, "GitHub 에서 최신 정보를 받지 못했습니다 (인터넷·로그인 확인).", log=log)
    ahead, behind = ahead_behind(repo)
    if behind <= 0:  # 이미 최신 (또는 원격 추적 브랜치 없음 — 푸시가 알아서 판단)
        return SyncResult(True, "GitHub 에 새 커밋 없음", log=log)
    if ahead == 0:  # 내 커밋이 없으면 앞으로 당기기만 — 커밋 안 된 변경이 있어도 겹치지 않으면 된다 (git pull --ff-only)
        ok, log = git(repo, "merge", "--ff-only", "@{u}", timeout=120)
        if not ok:
            return SyncResult(False, f"GitHub 커밋 {behind}개를 받지 못했습니다 — 커밋 안 된 변경이 같은 파일에 있는지 확인해 "
                                     "주세요 (커밋하거나 되돌린 뒤 다시).", log=log)
    else:
        ok, dirty = git(repo, "status", "--porcelain", "--untracked-files=no")
        if ok and dirty:  # rebase 는 커밋 안 된 변경이 있으면 시작하지 못한다 — 자동 stash 대신 사람에게 맡긴다
            return SyncResult(False, f"GitHub 에 이 PC 에 없는 커밋 {behind}개가 있지만, 커밋하지 않은 변경이 있어 자동으로 "
                                     "합치지 않았습니다 (푸시하지 않음). 먼저 커밋하거나 되돌린 뒤 다시 눌러 주세요.", log=dirty)
        result = _rebase(repo, behind)
        if result is not None:
            return result
    done = f"GitHub 에만 있던 커밋 {behind}개를 자동으로 합쳤습니다."
    if root is not None:  # 합친 결과 카탈로그가 여전히 읽히는지 — 깨졌으면 푸시하지 않는다
        try:
            n = len(Catalog.load(root).entries)
        except Exception as e:  # noqa: BLE001
            return SyncResult(False, f"{done} 그런데 카탈로그를 다시 읽지 못해 푸시하지 않았습니다: {e}", integrated=behind)
        done += f" 카탈로그 다시 읽기 확인: 항목 {n}개."
    return SyncResult(True, done, integrated=behind)


def git_sync_push(repo: Path, root: Path | None = None) -> tuple[SyncResult, bool, str]:
    """git_sync 후 푸시 → (합치기 결과, 푸시 성공, 푸시 출력). 합치기가 실패하면 푸시하지 않는다 (False, "")."""
    sync = git_sync(repo, root)
    if not sync.ok:
        return sync, False, ""
    ok, log = git_push(repo)
    return sync, ok, log


def web_url(remote: str) -> str | None:
    """git 원격 주소 → GitHub 웹 주소. (git@github.com:a/b.git · https://github.com/a/b.git → https://github.com/a/b)"""
    m = re.match(r"^(?:https?://(?:[^@/]+@)?|git@|ssh://git@)([^/:]+)[/:](.+?)(?:\.git)?/?$", remote.strip())
    return f"https://{m.group(1)}/{m.group(2)}" if m else None


@dataclass
class RepoInfo:
    """사이드바·푸시 결과에 보여 줄 GitHub 정보."""
    url: str | None  # https://github.com/<owner>/<repo>
    branch: str
    unpushed: int  # 아직 GitHub 에 올리지 않은 커밋 수 (원격 추적 브랜치가 없으면 -1)
    last_commit: str  # 이 폴더의 마지막 커밋 "abc1234 메시지 (2 hours ago)"
    behind: int = -1  # GitHub 에만 있고 이 PC 에 없는 커밋 수 (마지막 fetch 기준, 원격 추적 브랜치가 없으면 -1)

    def tree(self, subdir: str) -> str | None:
        return f"{self.url}/tree/{self.branch}/{subdir}".rstrip("/") if self.url else None

    def commit(self, sha: str) -> str | None:
        return f"{self.url}/commit/{sha}" if self.url and sha else None


def repo_info(repo: Path, subdir: str) -> RepoInfo:
    remote = git(repo, "remote", "get-url", "origin")
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD")[1] or "main"
    ahead, behind = ahead_behind(repo)
    last = git(repo, "log", "-1", "--format=%h %s (%cr)", "--", subdir)
    return RepoInfo(
        url=web_url(remote[1]) if remote[0] else None,
        branch=branch,
        unpushed=ahead,
        last_commit=last[1] if last[0] else "",
        behind=behind,
    )


def head_sha(repo: Path) -> str:
    ok, sha = git(repo, "rev-parse", "HEAD")
    return sha if ok else ""
