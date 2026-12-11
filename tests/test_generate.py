from types import SimpleNamespace

from rag.generate import (NOT_FOUND, SYSTEM, TRANSLATE_SYSTEM, answer, build_prompt,
                          needs_translation, translate_query)

CHUNKS = [{"source": "thesis.pdf", "page": 41, "text": "RAD-1 attains 2.26e-4"},
          {"source": "rules.md", "page": None, "section": "規則 4", "text": "規則 4：連續 8 點同側"}]


def _fake_client(seen, reply="答案 [1]"):
    def create(**kw):
        seen.update(kw)
        seen["calls"] = seen.get("calls", 0) + 1
        msg = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_prompt_numbers_and_citations():
    p = build_prompt("Q?", CHUNKS)
    assert "[1]（thesis.pdf 第 41 頁）RAD-1" in p
    assert "[2]（rules.md › 規則 4）規則 4" in p
    assert p.endswith("問題：Q?")


def test_system_prompt_requires_refusal():
    assert NOT_FOUND in SYSTEM


def test_answer_omits_temperature_by_default(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)
    seen = {}
    assert answer("Q?", CHUNKS, client=_fake_client(seen)) == "答案 [1]"
    assert "temperature" not in seen
    assert seen["model"] == "test-model"
    assert seen["messages"][0]["content"] == SYSTEM


def test_answer_passes_temperature_when_set(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_TEMPERATURE", "0")
    seen = {}
    answer("Q?", CHUNKS, client=_fake_client(seen))
    assert seen["temperature"] == 0.0


def test_needs_translation():
    assert needs_translation("Helmholtz 實驗用幾個點？")
    assert not needs_translation("How many collocation points?")


def test_translate_query_calls_llm_for_chinese(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    seen = {}
    out = translate_query("配置點有幾個？", client=_fake_client(seen, "  How many points?\n"))
    assert out == "How many points?"                      # 前後空白與換行要去掉
    assert seen["messages"][0]["content"] == TRANSLATE_SYSTEM
    assert seen["messages"][1]["content"] == "配置點有幾個？"


def test_translate_query_skips_english(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    seen = {}
    assert translate_query("How many points?", client=_fake_client(seen)) == "How many points?"
    assert seen.get("calls", 0) == 0                      # 英文問題不應該花錢呼叫 LLM


def test_translate_prompt_has_no_eval_answers():
    """翻譯指示不能偷放評測題的答案，否則評測結果失真。"""
    import json
    from pathlib import Path
    qa = Path(__file__).parents[1] / "eval" / "qa.jsonl"
    for line in qa.read_text(encoding="utf-8").splitlines():
        if line.strip():
            evidence = json.loads(line)["evidence"]
            assert evidence.lower() not in TRANSLATE_SYSTEM.lower()
            
            
def test_translate_query_keeps_only_last_line(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    messy = ('Translation of the user\'s question: "What value is ν?"\n\n'
             'Burgers equation viscosity coefficient value\n')
    out = translate_query("黏滯係數？", client=_fake_client({}, messy))
    assert out == "Burgers equation viscosity coefficient value"
