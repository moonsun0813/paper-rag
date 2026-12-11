from pathlib import Path

import pytest

from eval.run_eval import coverage, evaluate, is_hit, load_questions, mrr, recall_at_k
from rag.retrieve import Retriever

CHUNKS = [{"id": 0, "text": "alpha beta"}, {"id": 1, "text": "gamma  delta"},
          {"id": 2, "text": "epsilon"}]
QS = [{"question": "q1", "evidence": "gammadelta"},   # 空白不影響比對
      {"question": "q2", "evidence": "epsilon"},
      {"question": "q3", "evidence": "zeta"}]          # 永遠找不到
RANK = {"q1": [1, 0, 2], "q2": [0, 1, 2], "q3": [0, 1, 2]}
fn = lambda q, k: RANK[q][:k]  # noqa: E731


def test_is_hit_ignores_whitespace():
    assert is_hit("gamma  delta", "gamma delta")


def test_recall_and_mrr_known_values():
    assert recall_at_k(QS, fn, CHUNKS, 1) == pytest.approx(1 / 3)  # 只有 q1 命中
    assert recall_at_k(QS, fn, CHUNKS, 3) == pytest.approx(2 / 3)
    assert mrr(QS, fn, CHUNKS) == pytest.approx((1 + 1 / 3 + 0) / 3)


# ---------- 用真正的論文跑（論文沒有上傳 GitHub，所以 CI 上會自動跳過） ----------
THESIS = Path(__file__).parents[1] / "data" / "thesis.pdf"
needs_thesis = pytest.mark.skipif(not THESIS.exists(), reason="data/thesis.pdf 不在（未公開）")


@needs_thesis
@pytest.mark.parametrize("size", [200, 400, 800])
def test_every_evidence_is_findable(size):
    """評測題本身的檢查：每題的 evidence 都要完整出現在某一段（標記沒打錯、沒跨頁）。"""
    from rag.chunking import build_chunks

    r = Retriever(build_chunks(THESIS, size, 50))
    assert coverage(r, load_questions()) == []


@needs_thesis
def test_bm25_regression():
    from rag.chunking import build_chunks

    m = evaluate(Retriever(build_chunks(THESIS, 400, 50)), load_questions(), "bm25")
    assert m["R@5"] >= 0.40   # 目前 0.43；改了斷詞或切段後掉下去就會被抓到


@needs_thesis
def test_hybrid_not_worse_than_bm25():
    """需要向量化模型（第一次執行會下載）。下載不到時跳過。
    跑完 python -m eval.run_eval 後，可以把這裡改成「混合 R@3 >= 你量到的數字 - 0.05」。"""
    try:
        from rag.pipeline import load_retriever
        r = load_retriever(THESIS, index_root=THESIS.parents[1] / "index")
    except Exception as e:  # 沒網路、沒裝 sentence-transformers
        pytest.skip(f"向量化模型無法載入：{e}")
    qs = load_questions()
    assert evaluate(r, qs, "hybrid")["R@3"] >= evaluate(r, qs, "bm25")["R@3"]


def test_translate_all_only_translates_missing(tmp_path):
    from eval.run_eval import translate_all, load_translations
    path = tmp_path / "tr.json"
    path.write_text('{"舊題": "old"}', encoding="utf-8")
    calls = []

    def fake(q):
        calls.append(q)
        return f"EN:{q}"

    qs = [{"question": "舊題"}, {"question": "新題"}]
    tr = translate_all(qs, fake, path)
    assert calls == ["新題"]                                   # 已翻過的不再呼叫 LLM
    assert tr == {"舊題": "old", "新題": "EN:新題"}
    assert load_translations(path) == tr                       # 有存檔
    translate_all(qs, fake, path)
    assert calls == ["新題"]                                   # 第二次完全不呼叫
