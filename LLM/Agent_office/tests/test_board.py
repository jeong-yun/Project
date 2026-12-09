"""📺 전체 화면 보드 (board_ui.py) — 데이터 변환, 안전한 HTML, 화면 연기 테스트."""

import base64
import json
import re
from pathlib import Path

import board_ui
from core.config import load_models, load_settings

LINE_BREAKS = "\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"  # U+2028·2029 — 옛 브라우저는 스크립트 글 안의 이 글자를 줄 끝으로 읽는다

SNAP = {
    "collected_at": 1_700_000_000,
    "briefing": [
        {"text": "기업 82%가 AI 에이전트 관리에 자신 있다고 답했지만 충돌 해결 준비는 26%였습니다.",
         "links": [{"title": "기업 82% 'AI 에이전트 관리 자신'", "url": "https://www.newstap.co.kr/a", "source": "news", "date": "2026-10-21"},
                   {"title": "같은 소식", "url": "https://b.example/x", "source": "news", "date": "2026-10-21"}],
         "hype": []},
        {"text": "근거 없는 폭등 예측 " * 20, "links": [], "hype": ["수익 주장"]},
    ],
    # 실제 data/feeds/latest.json 의 글 모양 (뉴스 날짜는 published, 저장소는 extra 에 라이선스·언어)
    "items": [
        {"source": "news", "title": "뉴스 원문", "url": "https://n.example/1", "snippet": "원문 요약",
         "published": "2026-10-22", "author": "", "score": 0, "extra": {}},
        {"source": "github", "title": "acme/agent-kit", "url": "https://github.com/acme/agent-kit", "snippet": "kit",
         "published": "2026-09-01", "author": "acme", "score": 900,
         "extra": {"license": "MIT", "pushed_at": "2026-10-21", "language": "Python", "topics": []}},
        {"source": "github", "title": "acme/mcp-box", "url": "https://github.com/acme/mcp-box", "snippet": "box",
         "published": "2026-09-02", "author": "acme", "score": 1500,
         "extra": {"license": "MIT", "pushed_at": "2026-10-20", "language": "Go", "topics": []}},
    ],
}


def test_news_cards_from_briefing():
    cards = board_ui.news_cards(SNAP)
    assert len(cards) == 2
    first, second = cards
    assert first["src"] == "newstap.co.kr" and first["count"] == "2개 출처" and first["url"] == "https://www.newstap.co.kr/a"
    assert first["date"] == "2026-10-21" and not first["hype"]
    assert second["hype"] and len(second["sum"]) <= board_ui.SUMMARY_MAX and second["sum"].endswith("…")  # 3줄까지만


def test_news_cards_fall_back_to_raw_news_without_briefing():
    cards = board_ui.news_cards({"items": SNAP["items"]})
    assert [c["title"] for c in cards] == ["뉴스 원문"] and cards[0]["cat"] == "AI 뉴스"
    assert cards[0]["date"] == "2026-10-22"  # 원문 글의 날짜는 published
    assert board_ui.news_cards(None) == []


def test_keywords_prefer_top_repos_then_news_keywords():
    assert board_ui.keywords(SNAP, {}) == ["#mcp-box", "#agent-kit"]
    assert board_ui.keywords({"items": []}, {"feeds": {"news": {"keywords": ["AI 에이전트", "LLM"]}}}) == ["#AI에이전트", "#LLM"]


def test_tips_file_loads():
    tips = board_ui.load_tips()
    assert tips and all(t["tool"] and t["cmd"] and t["url"].startswith("https://") for t in tips)


def test_board_html_escapes_script_breakout():
    evil = {**SNAP, "briefing": [{"text": "</script><script>alert(1)</script>", "links": [], "hype": []}]}
    data = board_ui.board_data(evil, load_models(), load_settings())
    page = board_ui.board_html(data)
    payload = page.split("var D = ", 1)[1].split(";\n", 1)[0]
    assert "</script>" not in payload  # 데이터 속 글자가 스크립트를 끝내지 못한다
    assert json.loads(payload.replace("<\\/", "</"))["headline"].startswith("</script>")


def test_board_html_keeps_data_markup_out_of_the_script():
    """'</' 가 없어도 '<!--<script ' 가 든 글은 스크립트 블록이 끝나지 않게 만든다 (보드가 빈 틀만 보이고 멈춤).

    그래서 데이터의 '<' '>' '&' 와 줄 구분 문자(U+2028·2029)는 스크립트 안에 그대로 나오면 안 되고, 읽으면 원래 글이어야 한다.
    """
    data = board_ui.board_data(None, load_models(), load_settings())
    data["headline"] = "x <!--<script y"
    data["news"] = [{"cat": "AI 뉴스", "title": "</script><b>굵게</b>", "sum": "R&D 예산 <!-- 주석", "src": "e.example", "date": "",
                     "count": "", "hype": False, "url": "https://e.example/?a=1&b=2" + LINE_BREAKS + "<script >"}]
    page = board_ui.board_html(data)
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]  # 보드의 하나뿐인 인라인 스크립트
    payload = script.split("var D = ", 1)[1].split(";\n", 1)[0]
    assert not [ch for ch in "<>&" + LINE_BREAKS if ch in payload]
    assert "<!--" not in script and "<script" not in script.lower()
    assert script.rstrip().endswith("})();")  # 스크립트가 데이터에서 잘리지 않고 끝까지 있다
    assert json.loads(payload) == data  # 브라우저(JS)도 같은 표기를 같은 글자로 읽는다


def test_board_loads_the_qr_script_only_when_its_hash_matches():
    """보드 창은 부모 화면(로그인 없는 앱)에 접근할 수 있다 — 밖(cdnjs)에서 받는 스크립트는 내용 해시가 맞을 때만 실행돼야 한다."""
    page = board_ui.board_html(board_ui.board_data(None, load_models(), load_settings()))
    tags = re.findall(r"<script\b[^>]*\bsrc=[^>]*>", page)
    assert len(tags) == 1 and 'src="https://cdnjs.cloudflare.com/ajax/libs/qrcodejs/1.0.0/qrcode.min.js"' in tags[0]
    sri = "sha512-CNgIRecGo7nphbeZ04Sc13ka07paqdeTu0WR1IM4kNcpmBAUSHSQX0FslNhTDadL4O5SAGapGt4FodqL8My0mA=="
    assert f'integrity="{sri}"' in tags[0] and 'crossorigin="anonymous"' in tags[0]
    assert len(base64.b64decode(sri.split("-", 1)[1], validate=True)) == 64  # sha512 = 64바이트
    # 해시가 안 맞거나 인터넷이 없어 QRCode 가 없어도 보드는 계속 돈다 — QR 자리에 글자만 (try/catch)
    assert "try { new QRCode(" in page and 'catch (e) { box.textContent = "QR"; }' in page


def test_board_data_without_snapshot():
    data = board_ui.board_data(None, load_models(), load_settings())
    assert data["news"] == [] and "지금 수집" in data["headline"] and data["collected_at"] is None
    assert {l["name"] for l in data["lights"]} <= set(board_ui.STATUS_LABELS.values())
    assert data["market"] == []


def test_rotation_setting_reaches_template():
    assert board_ui.rotation({}) == (board_ui.ROTATE_SEC, board_ui.TIP_ROTATE_SEC)
    assert board_ui.rotation({"board": {"rotate_sec": 1, "tip_rotate_sec": "x"}}) == (3, board_ui.TIP_ROTATE_SEC)  # 3초 밑·잘못된 값은 막는다
    assert board_ui.rotation(load_settings()) == (8, 20)
    data = board_ui.board_data(SNAP, load_models(), {"board": {"rotate_sec": 12}})
    page = board_ui.board_html(data)
    payload = json.loads(page.split("var D = ", 1)[1].split(";\n", 1)[0].replace("<\\/", "</"))
    assert payload["rotate_sec"] == 12 and "NEWS_MS = (D.rotate_sec || 8) * 1000" in page
    assert 'bar.style.transition = "width " + NEWS_MS' in page  # 진행 막대도 같은 간격


def test_market_cells_reach_template():
    quotes = [{"name": "코스피", "ticker": "^KS11", "price": 2612.45, "change_pct": 0.52, "date": "2026-10-24"},
              {"name": "원/달러", "ticker": "KRW=X", "price": None, "change_pct": None, "date": ""}]
    data = board_ui.board_data(SNAP, load_models(), load_settings(), quotes)
    assert [(c["value"], c["change"], c["dir"], c["date"]) for c in data["market"]] == [
        ("2,612.45", "+0.52%", "up", "10/24"), ("—", "", "flat", "")]
    html = board_ui.market_strip_html(data["market"][:1])
    assert "2,612.45" in html and "▲ +0.52%" in html and "10/24" in html


def _app(tmp_path, monkeypatch, view):
    from streamlit.testing.v1 import AppTest

    data = tmp_path / "data"
    (data / "feeds").mkdir(parents=True)
    (data / "feeds" / "latest.json").write_text(json.dumps(SNAP, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("AGENT_OFFICE_DATA_DIR", str(data))
    monkeypatch.setenv("AGENT_OFFICE_RESULTS_DIR", str(tmp_path / "results"))
    settings = load_settings()
    settings.setdefault("feeds", {})["auto_collect"] = False
    monkeypatch.setattr("core.config.load_settings", lambda: settings)  # 화면을 열어도 실제 수집을 시작하지 않게
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=120)
    at.query_params["view"] = view
    return at


def test_board_page_renders_without_sidebar(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, board_ui.BOARD_VIEW)
    at.run()
    assert not at.exception
    assert not at.sidebar.radio  # 보드는 사이드바(화면 선택) 없이
    # 시세는 못 받아도 (테스트는 네트워크 금지) 보드는 그려지고 그 칸만 '—'
    page = at.get("iframe")[0].proto.srcdoc
    assert '"name": "코스피", "value": "—"' in page and '"rotate_sec": 8' in page and '"market_pending": false' in page


def test_home_shows_headline_and_board_link(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, "home")
    at.run()
    assert not at.exception
    assert any("오늘의 한 줄" in m.value and "에이전트 관리" in m.value for m in at.markdown)


def test_app_draws_html_frames_without_going_away_warning(tmp_path, monkeypatch):
    """보드·탭 제목 스크립트는 frame_ui.html_frame 으로 그린다 — 새 Streamlit 서버 기록에 '없어질 함수' 경고가 없어야 한다.

    Streamlit 1.66 은 `st.components.v1.html` 을 쓸 때마다 "will be removed after 2026-06-01" 을 남긴다 (1.43 은 경고가 없다).
    """
    import logging

    seen: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(record.getMessage())
    logger = logging.getLogger("streamlit.deprecation_util")
    logger.addHandler(handler)
    try:
        board = _app(tmp_path / "board", monkeypatch, board_ui.BOARD_VIEW)
        board.run()
        dept = _app(tmp_path / "dept", monkeypatch, "dept")  # 🏢 부서 업무 — 사이드바에 탭 제목 스크립트(높이 0 이던 창)
        dept.run()
    finally:
        logger.removeHandler(handler)
    assert not board.exception and not dept.exception
    assert board.get("iframe")[0].proto.srcdoc.startswith("<!doctype html>")
    assert any("__aoTitle" in f.proto.srcdoc for f in dept.get("iframe"))
    assert not [m for m in seen if "will be removed" in m]


def test_ui_avoids_deprecated_use_container_width(tmp_path, monkeypatch):
    """화면 코드 전체에서 없어질 인자 `use_container_width` 대신 `width` 를 쓰고, 메인·부서 화면에서 폐지 예정 경고가 없어야 한다."""
    import ast
    import logging
    import streamlit.deprecation_util as dep_util

    office_dir = Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for folder in (office_dir, office_dir / "core", office_dir / "core" / "harness", office_dir / "scripts"):
        for py in sorted(folder.glob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "use_container_width":
                            offenders.append(f"{py.relative_to(office_dir).as_posix()}:{node.lineno}")
    assert not offenders, f"use_container_width 사용처가 남아 있음: {offenders[:10]} (총 {len(offenders)}곳)"

    if hasattr(dep_util, "_shown_warnings"):
        dep_util._shown_warnings.clear()
    seen: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(record.getMessage())
    logger = logging.getLogger("streamlit.deprecation_util")
    logger.addHandler(handler)
    try:
        home = _app(tmp_path / "home", monkeypatch, "home")
        home.run()
    finally:
        logger.removeHandler(handler)
    assert not home.exception
    assert not [m for m in seen if "use_container_width" in m or "will be removed" in m]

