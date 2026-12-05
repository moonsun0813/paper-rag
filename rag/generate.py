"""組提示詞、呼叫 LLM。換 LLM 供應商時只需要改這個檔案。

預設使用 OpenAI Python SDK：
  - OPENAI_API_KEY：金鑰（放環境變數，不寫進程式碼）
  - LLM_MODEL：模型名稱（模型與價格變動很快，請自己填當時選定的模型）
  - OPENAI_BASE_URL：（選填）使用相容 OpenAI 格式的其他供應商時設定
"""
from __future__ import annotations

import os

from rag.chunking import cite

NOT_FOUND = "文件中找不到相關資訊"

SYSTEM = (
    "你是文件問答助理。只能根據提供的段落回答，不可使用段落以外的知識。"
    "每個論點後面用 [編號] 標出出處。"
    f"如果段落中找不到答案，直接回答「{NOT_FOUND}」，不要猜測。"
    "使用繁體中文回答；數學符號、專有名詞與數字保留原文。"
)


def get_model() -> str:
    model = os.environ.get("LLM_MODEL")
    if not model:
        raise RuntimeError("請先設定環境變數 LLM_MODEL（填入你選定的模型名稱）")
    return model


def build_prompt(question: str, chunks: list[dict]) -> str:
    ctx = "\n\n".join(f"[{i + 1}]（{cite(c)}）{c['text']}" for i, c in enumerate(chunks))
    return f"參考段落：\n{ctx}\n\n問題：{question}"


def answer(question: str, chunks: list[dict], client=None) -> str:
    from openai import OpenAI

    client = client or OpenAI()  # 自動讀取環境變數 OPENAI_API_KEY（與 OPENAI_BASE_URL）
    params = {
        "model": get_model(),
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": build_prompt(question, chunks)}],
    }
    # 有些模型不接受 temperature，所以只在有設定環境變數時才傳
    if (t := os.environ.get("LLM_TEMPERATURE")) is not None:
        params["temperature"] = float(t)
    resp = client.chat.completions.create(**params)
    return resp.choices[0].message.content