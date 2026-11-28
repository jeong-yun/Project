"""여러 화면·모듈이 함께 쓰는 것: 폴더 경로, 모델 만들기, '지시가 아닌 데이터' 표시선.

경로는 이 파일 위치를 기준으로 잡는다 — 어느 폴더에서 실행해도 같은 파일을 읽는다.
"""

import os
from pathlib import Path

from langchain_openai import ChatOpenAI

BASE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = BASE_DIR / "prompts"
VOCAB_DIR = BASE_DIR / "English_word"  # 단어장 저장 (vocab.json, audio/)

# 화면에서 고를 수 있는 모델 이름
MODEL_CHOICES = ("gpt-5.1", "gpt-4.1", "gpt-4.1-mini")


def make_llm(model: str, temperature: float = 0.0) -> ChatOpenAI:
    """모델 이름에 맞게 ChatOpenAI 객체를 만든다.

    gpt-5 계열(gpt-5, gpt-5.1 등)은 temperature 를 바꿀 수 없어 0 을 주면 400 오류가 난다고 알려져 있다
    (이 저장소에서 실제 호출로 확인하지는 않았다). 그래서 gpt-5 계열이면 temperature 를 넘기지 않는다.
    """
    if model.startswith("gpt-5"):
        return ChatOpenAI(model=model)
    return ChatOpenAI(model=model, temperature=temperature)


def enable_langsmith(project_name: str) -> None:
    """LangSmith 키(LANGSMITH_API_KEY 또는 LANGCHAIN_API_KEY)가 있으면 호출 기록을 켠다. 키가 없으면 아무것도 안 한다.

    예전에 쓰던 langchain_teddynote.logging.langsmith 와 같은 일을 한다. 그 패키지는 langchain 본체·langgraph·
    pinecone 등을 함께 설치해, 이 몇 줄 때문에 보안 권고가 걸린 langchain 본체가 따라 들어왔다.
    """
    if not (os.environ.get("LANGSMITH_API_KEY", "").strip() or os.environ.get("LANGCHAIN_API_KEY", "").strip()):
        return
    os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = project_name


# --- '지시가 아닌 데이터' 표시선 -------------------------------------------------
# 모델 응답·문서 조각처럼 밖에서 온 글을 프롬프트에 넣을 때 이 표시선으로 감싼다.
DATA_OPEN = "<<<데이터 시작>>>"
DATA_CLOSE = "<<<데이터 끝>>>"


def as_data(text) -> str:
    """표시선 안에 넣을 글에서 표시선 흉내를 무력화한다.

    글 안에 '<<<데이터 끝>>>' 을 적어 표시선을 일찍 닫은 척하는 것을 막는다 (꺾쇠를 다른 글자로 바꾼다).
    """
    return str(text).replace("<<<", "‹‹‹").replace(">>>", "›››")


# --- 화면에 그릴 때: 밖에서 온 글의 그림·링크 문법 끄기 -----------------------------
def defuse_md(text) -> str:
    """모델 답·문서 제목·파일 이름처럼 밖에서 온 글을 Markdown 으로 그리기 전에, 그림·링크 문법을 글자로 바꾼다.

    st.write·st.markdown·st.warning·expander 제목은 `![이름](주소)` 를 그림으로 그리고, 그림은 브라우저가 그 주소를
    저절로 부른다 — 올린 문서나 모델 답이 주소를 정하면 다른 문서 내용이 그 주소에 실려 나갈 수 있다. 그래서
    역슬래시를 하나 넣어 문법을 끈다 (화면에는 글자가 그대로 보인다. 코드 블록 안에서는 그 역슬래시가 보인다).
      `![` → 그림이 되지 않게
      `](` → 주소를 숨긴 링크가 되지 않게 (주소가 글자로 보인다)
      `]:` → '[1]: 주소' 한 줄로 출처 번호 [1] 을 링크로 바꾸지 못하게
    [1]·[2] 같은 출처 번호는 그대로다. 주소만 적은 글(http://…)은 눌러야 열리는 '보이는 링크'로 남는다.
    """
    return str(text).replace("![", r"!\[").replace("](", r"]\(").replace("]:", r"]\:")
