from types import SimpleNamespace

from rag.generate import NOT_FOUND, SYSTEM, answer, build_prompt

CHUNKS = [{"source": "thesis.pdf", "page": 41, "text": "RAD-1 attains 2.26e-4"},
          {"source": "rules.md", "page": None, "section": "規則 4", "text": "規則 4：連續 8 點同側"}]


def test_prompt_numbers_and_citations():
    p = build_prompt("Q?", CHUNKS)
    assert "[1]（thesis.pdf 第 41 頁）RAD-1" in p
    assert "[2]（rules.md › 規則 4）規則 4" in p
    assert p.endswith("問題：Q?")


def test_system_prompt_requires_refusal():
    assert NOT_FOUND in SYSTEM


def _fake_client(seen):
    def create(**kw):
        seen.update(kw)
        msg = SimpleNamespace(content="答案 [1]")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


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