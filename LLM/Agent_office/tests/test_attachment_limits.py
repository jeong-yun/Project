"""첨부 파일을 읽을 때의 한도 — 작은 파일이 메모리·시간을 크게 쓰지 못하게 막는지 본다.

  1. 압축 풀기 (.hwp · .hwpx · .docx) — 풀린 크기를 MAX_UNPACKED 로 묶는다 (core/doc_text.py)
  2. 마크다운 제목·표 찾기와 줄 끝 공백 지우기 — 긴 공백·빈 줄에서도 글 길이에 비례하는 시간만 쓴다 (core/doc_text.py)
  3. PDF 쪽 → 그림 — 파일에 적힌 쪽 크기가 커도 화소 수를 MAX_PDF_PIXELS 로 묶는다 (core/vision.py)

모든 입력은 테스트 안에서 만든 무해한 것이다 (같은 글자·공백·빈 줄 반복, 빈 PDF). 한도를 작게 바꿔(monkeypatch) 파일도 작게 만든다.
네트워크·모델 호출 없음.
"""

import io
import random
import re
import struct
import time
import tracemalloc
import types
import warnings
import zipfile
import zlib

import pytest

from core import doc_text, floorplan_import, vision
from core.doc_text import DocReadError, read_bytes
from core.tools import attachments
from tests.test_career import make_docx, make_hwp

KB, MB = 1024, 1024 * 1024
LIMIT = 256 * KB  # 테스트에서 쓰는 MAX_UNPACKED (.hwp · .hwpx)
DOCX_LIMIT = 2 * MB  # .docx 테스트용 — python-docx 가 만든 작은 문서도 풀면 약 0.8MB 다 (기본 스타일)
BIG = 8 * MB  # 풀리면 이만큼 되는 내용 (한도의 32배)


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(doc_text, "MAX_UNPACKED", LIMIT)


def read_peak(name: str, data: bytes) -> tuple[Exception | None, int]:
    """read_bytes 를 한 번 돌려 (난 오류, 그동안 파이썬이 잡은 메모리의 최고점 바이트).

    시간과 달리 PC 속도에 흔들리지 않는다 — 한도를 넘는 내용을 끝까지 풀었는지를 이 값으로 본다."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        read_bytes(name, data)
        error = None
    except Exception as e:  # noqa: BLE001 — 어떤 오류로 멈췄는지는 테스트가 따로 본다
        error = e
    finally:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return error, peak


def make_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buf.getvalue()


def understate(data: bytes, name: str, size: int, content: bytes) -> bytes:
    """zip 안 name 의 '풀린 크기'를 실제보다 작게(size) 적는다 — CRC 도 내용의 앞 size 바이트에 맞춘다.

    적힌 크기를 믿는 검사만으로는 막지 못하는 파일 (zipfile 의 read 는 압축을 끝까지 푼 뒤에 적힌 크기로 자른다)."""
    archive = zipfile.ZipFile(io.BytesIO(data))
    central = archive.start_dir  # 중앙 디렉터리 — 항목마다 46바이트 + 이름 + 덧붙임 + 설명
    for info in archive.infolist():
        if info.filename == name:
            break
        central += 46 + sum(struct.unpack_from("<HHH", data, central + 28))
    out, crc = bytearray(data), zlib.crc32(content[:size])
    for at, crc_at, size_at in ((central, 16, 24), (info.header_offset, 14, 22)):  # 중앙 디렉터리 · 파일 앞 머리
        struct.pack_into("<I", out, at + crc_at, crc)
        struct.pack_into("<I", out, at + size_at, size)
    assert zipfile.ZipFile(io.BytesIO(bytes(out))).getinfo(name).file_size == size
    return bytes(out)


def section_xml(text: str = "", padding: int = 0) -> bytes:
    """한글(.hwpx) 구역 하나 — 문단 하나와, 압축이 아주 잘 되는 공백 padding 바이트."""
    return (f'<sec xmlns:hp="urn:test"><hp:p><hp:run><hp:t>{text}</hp:t></hp:run></hp:p>'.encode("utf-8")
            + b" " * padding + b"</sec>")


# ─── 1. 압축 풀기 한도 ─────────────────────────────────────────────────────


def test_normal_small_documents_still_read(monkeypatch):
    monkeypatch.setattr(doc_text, "MAX_UNPACKED", LIMIT)
    assert "분류 시간" in read_bytes("a.hwp", make_hwp(["분류 시간을 줄였다"])).text
    assert read_bytes("a.hwpx", make_zip({"Contents/section0.xml": section_xml("분류 시간")})).text == "분류 시간"
    monkeypatch.setattr(doc_text, "MAX_UNPACKED", DOCX_LIMIT)
    doc = read_bytes("a.docx", make_docx(["분류 시간을 줄였다"], [["기술", "Python"]]))
    assert "분류 시간" in doc.text and doc.table_heads == [["기술", "Python"]]


def test_hwp_section_that_inflates_past_limit_is_refused(small_limit):
    bomb = make_hwp(["가" * 2000] * 1000)  # 같은 문단 반복 — 풀리면 약 4MB (한도의 16배)
    assert len(bomb) < 64 * KB
    read_bytes("a.hwp", make_hwp(["보통 문서"]))  # 처음 읽을 때의 import 가 메모리 값에 섞이지 않게
    error, peak = read_peak("a.hwp", bomb)
    assert isinstance(error, DocReadError) and "너무 커서" in str(error)
    assert peak < 2 * MB  # 한도(256KB) 근처에서 멈췄다 — 끝까지 풀었다면 4MB 를 넘는다


@pytest.mark.parametrize("flags", [1, 0])  # 압축 / 압축 안 함
def test_hwp_sections_share_one_limit(monkeypatch, flags):
    """구역 하나는 한도 안이어도 합치면 넘는 문서 — 같은 스트림을 두 구역이 가리키는 파일을 흉내 낸다."""
    import olefile

    class TwoSections(olefile.OleFileIO):
        def listdir(self, *args, **kwargs):
            return [*super().listdir(*args, **kwargs), ["BodyText", "Section1"]]

        def openstream(self, entry):
            return super().openstream(["BodyText", "Section0"] if entry == ["BodyText", "Section1"] else entry)

    data = make_hwp(["가" * 1000] * 20, flags)  # 구역 하나에 드는 한도 약 41~45KB (읽은 스트림 + 푼 글)
    monkeypatch.setattr(doc_text, "MAX_UNPACKED", 64 * KB)
    assert read_bytes("a.hwp", data).units.startswith("구역 1개")
    monkeypatch.setattr(olefile, "OleFileIO", TwoSections)
    with pytest.raises(DocReadError, match="너무 커서"):
        read_bytes("a.hwp", data)
    monkeypatch.setattr(doc_text, "MAX_UNPACKED", 128 * KB)
    assert read_bytes("a.hwp", data).units.startswith("구역 2개")


def test_hwpx_section_that_inflates_past_limit_is_refused(small_limit):
    bomb = make_zip({"Contents/section0.xml": section_xml("가", BIG)})
    assert len(bomb) < 16 * KB
    error, peak = read_peak("a.hwpx", bomb)
    assert isinstance(error, DocReadError) and "너무 커서" in str(error)
    assert peak < 2 * MB
    upload = types.SimpleNamespace(name="큰 문서.hwpx", getvalue=lambda: bomb)  # 화면의 맡기기 전 검사도 같은 안내를 보여 준다
    assert attachments.check([upload]) == [f"'큰 문서.hwpx': {doc_text.TOO_BIG}"]


def test_hwpx_same_section_listed_many_times_is_refused():
    """같은 구역 이름이 여러 번 적힌 zip — zipfile 은 그때마다 마지막 것을 다시 푼다 (적힌 압축 크기의 합이 파일보다 커진다)."""
    rng = random.Random(17)
    section = section_xml("".join(rng.choice("0123456789") for _ in range(20_000)))  # 압축이 잘 안 되는 글
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # zipfile 의 'Duplicate name' 알림
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for content in (b"", b"", section):
                z.writestr("Contents/section0.xml", content)
    with pytest.raises(DocReadError, match="너무 커서"):
        read_bytes("a.hwpx", buf.getvalue())


def test_hwpx_with_understated_size_is_not_inflated_whole(small_limit):
    xml = section_xml("가", BIG)
    lying = understate(make_zip({"Contents/section0.xml": xml}), "Contents/section0.xml", 100, xml)
    error, peak = read_peak("a.hwpx", lying)
    assert peak < 2 * MB
    assert isinstance(error, DocReadError)  # 적힌 크기만큼만 읽으면 잘린 XML — 읽을 수 없는 파일로 안내


def test_hwpx_sections_share_one_limit_and_member_count_is_capped(small_limit, monkeypatch):
    half = section_xml("가", LIMIT * 2 // 3)
    assert read_bytes("a.hwpx", make_zip({"Contents/section0.xml": half})).text == "가"
    with pytest.raises(DocReadError, match="너무 커서"):
        read_bytes("a.hwpx", make_zip({"Contents/section0.xml": half, "Contents/section1.xml": half}))
    many = make_zip({"Contents/section0.xml": section_xml("가"), **{f"BinData/{i}.bin": b"" for i in range(20)}})
    assert read_bytes("a.hwpx", many).text == "가"
    monkeypatch.setattr(doc_text, "MAX_MEMBERS", 10)
    with pytest.raises(DocReadError, match="너무 커서"):
        read_bytes("a.hwpx", many)


def test_parsed_parts_have_a_smaller_limit_than_the_whole_file(monkeypatch):
    """읽어서 구조로 만드는 부분(.hwpx 구역 XML · .hwp 본문 · .docx 의 XML)은 전체 한도보다 작은 MAX_PARSED 로 따로 묶는다 —
    풀린 1MB 를 읽는 데 메모리가 수십 MB 들어서(이 PC 실측 27~39배), 전체 한도(100MB)만으로는 수 GB 를 쓴다."""
    monkeypatch.setattr(doc_text, "MAX_PARSED", LIMIT)  # 전체 한도(MAX_UNPACKED)는 기본값 그대로
    for name, data in (("큰 구역.hwpx", make_zip({"Contents/section0.xml": section_xml("본문", BIG)})),
                       ("큰 본문.hwp", make_hwp(["가" * 2000] * 2000)),  # 풀리면 약 8MB
                       ("큰 문서.docx", padded_docx(BIG)[0])):
        error, peak = read_peak(name, data)
        assert isinstance(error, DocReadError) and str(error) == doc_text.TOO_BIG, name
    monkeypatch.setattr(doc_text, "MAX_PARSED", 64 * MB)
    assert "본문" in read_bytes("보통.hwpx", make_zip({"Contents/section0.xml": section_xml("본문", 300 * KB)})).text


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_zip_members_packed_another_way_are_refused(method):
    """Word·한글은 zip 안 파일을 '저장'이나 deflate 로만 담는다. 다른 압축 방식은 파이썬 버전에 따라 '적힌 크기만큼만 읽기'가
    푸는 양을 묶지 못한다 (3.13.16 보다 앞선 zipfile) — 방식부터 보고 읽지 않는다."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as z:
        z.writestr("Contents/section0.xml", section_xml("본문"))
    with pytest.raises(DocReadError, match="압축 방식"):
        read_bytes("다른 압축.hwpx", buf.getvalue())
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(make_docx(["본문"], [["기술", "Python"]]))) as src, zipfile.ZipFile(docx_buf, "w", method) as dst:
        for item in src.infolist():
            dst.writestr(item.filename, src.read(item.filename))
    with pytest.raises(DocReadError, match="압축 방식"):
        read_bytes("다른 압축.docx", docx_buf.getvalue())


def test_docx_looks_up_each_style_once_and_skips_empty_paragraphs(monkeypatch):
    """문단마다 스타일 이름을 찾으면(python-docx 가 문서 스타일표를 훑는다) 빈 문단만 잔뜩 든 작은 파일로도 몇 분~몇 시간이 걸린다.
    글이 있는 문단만, 같은 스타일은 한 번만 찾는다 — 제목은 전과 같이 찾는다."""
    import docx
    from docx.text.paragraph import Paragraph

    document = docx.Document()
    document.add_heading("첫 제목", level=1)
    for i in range(40):
        document.add_paragraph(f"본문 {i}" if i % 2 else "")
    document.add_heading("둘째 제목", level=2)
    buf = io.BytesIO()
    document.save(buf)
    calls: list[int] = []
    real = Paragraph.style
    monkeypatch.setattr(Paragraph, "style", property(lambda self: (calls.append(1), real.fget(self))[1]))
    read = doc_text.read_docx_full(buf.getvalue())
    assert read.headings == ["첫 제목", "둘째 제목"] and "본문 39" in read.text
    assert len(calls) <= 6, len(calls)  # 스타일 종류 수만큼 (전에는 문단마다 두 번 = 84번)


def padded_docx(padding: int) -> tuple[bytes, bytes]:
    """보통 Word 파일의 본문(word/document.xml) 뒤에 공백 padding 바이트를 붙인 것 → (파일, 그 본문 XML)."""
    source = zipfile.ZipFile(io.BytesIO(make_docx(["분류 시간을 줄였다"], [["기술", "Python"]])))
    files = {name: source.read(name) for name in source.namelist()}
    files["word/document.xml"] += b" " * padding  # 뿌리 요소 뒤의 공백은 올바른 XML 이다
    return make_zip(files), files["word/document.xml"]


def test_docx_part_that_inflates_past_limit_is_refused(monkeypatch):
    monkeypatch.setattr(doc_text, "MAX_UNPACKED", DOCX_LIMIT)
    assert "분류 시간" in read_bytes("a.docx", padded_docx(1000)[0]).text  # 같은 방법으로 만든 작은 파일은 읽힌다
    bomb, _ = padded_docx(4 * BIG)  # 풀리면 32MB (한도의 16배)
    assert len(bomb) < 128 * KB
    error, peak = read_peak("a.docx", bomb)
    assert isinstance(error, DocReadError) and "너무 커서" in str(error)
    assert peak < 8 * MB


def test_docx_with_understated_size_is_not_inflated_whole(monkeypatch):
    monkeypatch.setattr(doc_text, "MAX_UNPACKED", DOCX_LIMIT)
    read_bytes("a.docx", padded_docx(1000)[0])  # python-docx import 가 메모리 값에 섞이지 않게
    bomb, xml = padded_docx(4 * BIG)
    error, peak = read_peak("a.docx", understate(bomb, "word/document.xml", 100, xml))
    assert peak < 8 * MB  # 끝까지 풀었다면 32MB 를 넘는다
    assert isinstance(error, DocReadError)


# ─── 2. 마크다운 제목·표 · 줄 끝 공백 ──────────────────────────────────────

OLD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.M)  # 고치기 전 식 — 보통 글에서 결과가 같은지 견줄 기준
OLD_TABLE_HEAD = re.compile(r"^\s*\|(.+)\|\s*\n\s*\|?\s*:?-{3,}", re.M)


def old_structure(text: str) -> tuple[list[str], list[list[str]]]:
    text = re.sub(r"```.*?```", "", text or "", flags=re.S)
    heads = [m.group(1).strip() for m in OLD_HEADING.finditer(text)]
    tables = [[c.strip() for c in m.group(1).split("|") if c.strip()] for m in OLD_TABLE_HEAD.finditer(text)]
    return heads, [t for t in tables if t]


def old_clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n").replace("\x0b", "\n")
    text = doc_text.XML_BAD.sub("", text)
    text = re.sub("[ \t ]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


ORDINARY_MD = [
    "# 경력 요약\n\n본문\n\n## 1. 회사 업무 ##\n\n### 보안 로그 분석   \n#### C# 과 F# ####  \n",
    "   # 들여쓰기 3칸\n    # 들여쓰기 4칸은 코드\n#해시태그\n####### 일곱 개는 제목이 아니다\n# a ## b ##\n# ###\n",
    "# 줄바꿈이 CRLF\r\n\r\n| 기술 | 기간 |\r\n|---|---|\r\n| Python | 2022 |\r\n",
    "#　전각 공백 뒤 제목\n# 줄 바꿈 없는 공백\t\n# 끝에 공백과 탭 \t \n",
    "| 업무 명 | 기간 | 역할 |\n| :--- | ---: | :-: |\n| 가 | 나 | 다 |\n\n글\n\n  | a | b |  \n  |---|---|\n",
    "| 머리글 |\n\n|---|\n\n| 줄만 있는 글 | 표 아님 |\n| 다음 줄 | 구분선 없음 |\n\n|a|b|\n---|---\n",
    "```\n# 코드 안 제목\n| x | y |\n|---|---|\n```\n# 코드 밖 제목\n",
    "제목 없음\n\n\n\n글만 있는 문서   \n   \n\t\n끝",
    "",
]


def test_markdown_structure_is_unchanged_on_ordinary_documents():
    for text in ORDINARY_MD:
        assert doc_text.md_structure(text) == old_structure(text), text
    assert doc_text.md_structure(ORDINARY_MD[0])[0] == ["경력 요약", "1. 회사 업무", "보안 로그 분석", "C# 과 F#"]
    assert doc_text.md_structure(ORDINARY_MD[4])[1] == [["업무 명", "기간", "역할"], ["a", "b"]]


def test_table_heads_and_clean_match_old_code_on_random_small_texts():
    """표 머리글 찾기와 _clean 은 결과가 옛 식과 완전히 같아야 한다 — 씨앗을 고정한 짧은 무작위 글로 견준다."""
    rng = random.Random(17)
    for _ in range(3000):
        table = "".join(rng.choice("|-: \n\ta") for _ in range(rng.randint(0, 24)))
        assert doc_text.md_structure(table)[1] == old_structure(table)[1], repr(table)
        text = "".join(rng.choice(" \t \n\ra") for _ in range(rng.randint(0, 24)))
        assert doc_text._clean(text) == old_clean(text), repr(text)


def test_headings_match_old_code_on_random_small_texts_with_text_after_the_hashes():
    """제목은 '#' 뒤 글이 같은 줄에 있을 때 옛 식과 같다. '#' 만 있는 줄은 이제 제목이 아니다 (아래 테스트)."""
    rng = random.Random(17)
    hash_only = re.compile(r"^\s*#+\s*$", re.M)
    compared = 0
    for _ in range(6000):
        text = "".join(rng.choice("# \n\tab") for _ in range(rng.randint(0, 20)))
        if hash_only.search(text):
            continue
        compared += 1
        assert doc_text.md_structure(text)[0] == old_structure(text)[0], repr(text)
    assert compared > 1000


def test_hash_only_line_is_not_a_heading():
    """옛 식은 '#' 만 있는 줄 뒤의 줄바꿈까지 공백으로 삼켜 다음 줄 글을 제목으로 읽었다 — 제목은 한 줄 안에서만 본다."""
    assert doc_text.md_structure("##\n본문 첫 줄\n\n# 진짜 제목\n###   \n")[0] == ["진짜 제목"]


@pytest.mark.parametrize("name, text", [
    ("제목 뒤 긴 공백.md", "# a" + " " * 3000 + "b"),
    ("제목의 긴 # 묶음.md", "# " + "#" * 60_000 + "a"),
    ("빈 줄만 많은 글.md", "\n" * 150_000),
    ("표 머리글 뒤 빈 줄.md", "| a |\n" + "\n" * 2000 + "x"),
    ("줄바꿈 없는 긴 공백.txt", " " * 150_000),
])
def test_long_whitespace_runs_are_read_in_linear_time(name, text):
    """고치기 전에는 이 크기에서 각각 20초 넘게 걸렸다 (공백 길이의 제곱·세제곱). 지금은 수십 ms — 넉넉히 10초로 잡는다."""
    started = time.perf_counter()
    doc = read_bytes(name, text.encode("utf-8"))
    assert time.perf_counter() - started < 10
    assert doc.chars <= doc_text.MAX_CHARS


# ─── 3. PDF 쪽 → 그림 ──────────────────────────────────────────────────────


def blank_pdf(width: float, height: float) -> bytes:
    """빈 한 쪽짜리 PDF — 쪽 크기(MediaBox, pt)만 정한다."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


def png_size(png: bytes) -> tuple[int, int]:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", png[16:24])


def test_normal_pdf_pages_keep_the_usual_scale():
    assert png_size(vision.pdf_page_png(blank_pdf(595, 842))) == (1190, 1684)  # A4 — 2배율 그대로
    for width, height in [(842, 1191), (2384, 3370), (2592, 3456)]:  # A3 · A0 · ARCH E(36×48인치) 도면
        assert vision.pdf_scale(width, height) == vision.PDF_SCALE


def test_pdf_page_with_huge_declared_size_is_rendered_within_pixel_cap(monkeypatch):
    monkeypatch.setattr(vision, "MAX_PDF_PIXELS", 1_000_000)
    width, height = png_size(vision.pdf_page_png(blank_pdf(2000, 1000)))  # 2배율이면 4000×2000 = 800만 화소
    assert width * height <= 1_000_000 * 1.01 and abs(width / height - 2) < 0.01  # 한도 안, 가로세로 비율은 그대로


def test_pdf_scale_bounds_any_declared_page_size():
    for width, height in [(14_400, 14_400), (200_000, 200_000), (5_000, 3_000_000)]:  # 그리지 않고 배율만 본다
        scale = vision.pdf_scale(width, height)
        assert 0 < scale < vision.PDF_SCALE and width * scale * height * scale <= vision.MAX_PDF_PIXELS * 1.01
    for width, height in [(1e9, 0.001), (0, 100), (float("nan"), 100), (float("inf"), 100)]:  # 그릴 수 없는 쪽
        with pytest.raises(ValueError, match="쪽 크기"):
            vision.pdf_scale(width, height)


def test_floorplan_import_reports_pdf_page_that_cannot_be_rendered(tmp_path):
    odd = tmp_path / "plan.pdf"
    odd.write_bytes(blank_pdf(1_000_000_000, 0.001))  # 가로 10억 pt · 세로 0.001 pt
    result = floorplan_import.import_file(odd, None)
    assert result.layout is None and "쪽 크기" in result.notes[0]
