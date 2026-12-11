"""組提示詞、呼叫 LLM。換 LLM 供應商時只需要改這個檔案。

預設使用 OpenAI Python SDK：
  - OPENAI_API_KEY：金鑰（放環境變數，不寫進程式碼）
  - LLM_MODEL：模型名稱（模型與價格變動很快，請自己填當時選定的模型）
  - OPENAI_BASE_URL：（選填）使用相容 OpenAI 格式的其他供應商時設定
  - LLM_TEMPERATURE：（選填）有些模型不接受 temperature，只有設定時才傳
"""
from __future__ import annotations

import os
import re

from rag.chunking import cite

NOT_FOUND = "文件中找不到相關資訊"

SYSTEM = (
    "你是文件問答助理。只能根據提供的段落回答，不可使用段落以外的知識。"
    "每個論點後面用 [編號] 標出出處。"
    f"如果段落中找不到答案，直接回答「{NOT_FOUND}」，不要猜測。"
    "使用繁體中文回答；數學符號、專有名詞與數字保留原文。"
)

# 翻譯用的指示。注意：這裡只能放「一般性」的領域提示，
# 絕對不能放評測題裡的詞（例如把「配置點」的正確翻譯寫進來），否則評測結果就失真了。
TRANSLATE_SYSTEM = (
    "You translate a user's question about a research paper into an English search query. "
    "The paper is about physics-informed neural networks, partial differential equations "
    "and numerical methods. Use the standard technical terminology of that field. "
    "Keep equation names, method names, symbols and numbers unchanged. "
    "Output only the English query, with no explanation."
)

_CJK = re.compile(r"[一-鿿]")


def get_model() -> str:
    model = os.environ.get("LLM_MODEL")
    if not model:
        raise RuntimeError("請先設定環境變數 LLM_MODEL（填入你選定的模型名稱）")
    return model


def _chat(system: str, user: str, client=None) -> str:
    """呼叫一次 LLM，回傳文字。answer() 和 translate_query() 共用。"""
    from openai import OpenAI

    client = client or OpenAI()  # 自動讀取環境變數 OPENAI_API_KEY（與 OPENAI_BASE_URL）
    params = {
        "model": get_model(),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }
    # 有些模型不接受 temperature，所以只在有設定環境變數時才傳
    if (t := os.environ.get("LLM_TEMPERATURE")) is not None:
        params["temperature"] = float(t)
    resp = client.chat.completions.create(**params)
    return resp.choices[0].message.content


def build_prompt(question: str, chunks: list[dict]) -> str:
    ctx = "\n\n".join(f"[{i + 1}]（{cite(c)}）{c['text']}" for i, c in enumerate(chunks))
    return f"參考段落：\n{ctx}\n\n問題：{question}"


def answer(question: str, chunks: list[dict], client=None) -> str:
    return _chat(SYSTEM, build_prompt(question, chunks), client)


def needs_translation(question: str) -> bool:
    """問題裡有中文才需要翻譯；本來就是英文的問題直接用。"""
    return bool(_CJK.search(question))


def _clean_query(text: str) -> str:
    """LLM 偶爾會在翻譯前加說明文字。只取最後一行非空白的內容，並去掉前後引號。"""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1].strip('"\'') if lines else ""


def translate_query(question: str, client=None) -> str:
    """把中文問題翻成英文檢索句。英文問題原樣回傳，不呼叫 LLM。"""
    if not needs_translation(question):
        return question
    return _clean_query(_chat(TRANSLATE_SYSTEM, question, client))