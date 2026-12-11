import numpy as np

from rag.retrieve import Retriever, rrf, tokenize, vector_search


class StubModel:
    """假的向量化模型：用字母出現次數當向量，不需要下載任何東西。"""

    def encode(self, texts, normalize_embeddings=True, **_):
        V = np.array([[t.count(ch) for ch in "abcdefghij"] for t in texts], dtype=float)
        if normalize_embeddings:
            V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
        return V


def test_vector_search_is_cosine_ranking():
    model = StubModel()
    docs = ["aaaa", "bbbb", "aabb"]
    E = model.encode(docs)
    assert vector_search("aaa", model, E, k=3) == [0, 2, 1]


def test_rrf_known_scores():
    # 文件 1 在兩個排名都是第 2 名：2/(60+2)；文件 0 只在第一個排名第 1 名：1/61
    # 2/62 ≈ 0.03226 > 1/61 ≈ 0.01639，所以文件 1 排第一
    assert rrf([[0, 1], [2, 1]])[0] == 1
    assert rrf([[5]]) == [5]


def test_rrf_tie_is_deterministic():
    assert rrf([[3, 7], [7, 3]]) == [3, 7]


def test_tokenize_keeps_codes_and_drops_stopwords():
    toks = tokenize("s059 有沒有觸發規則 2？Burgers 的 L2 誤差是多少")
    assert "s059" in toks and "burgers" in toks and "l2" in toks
    assert "的" not in toks and "多少" not in toks and "？" not in toks


def test_retriever_methods_agree_on_obvious_query():
    chunks = [{"id": i, "text": t} for i, t in enumerate(
        ["Burgers equation viscosity", "Helmholtz equation exact solution", "aaaa"])]
    model = StubModel()
    r = Retriever(chunks, model.encode([c["text"] for c in chunks]), model)
    assert r.search("Helmholtz exact solution", 1, "bm25") == [1]
    assert len(r.search("Helmholtz", 3, "hybrid")) == 3


def test_tokenize_normalizes_subscripts_and_fullwidth():
    assert "d2" in tokenize("子群大小為 2 時 d₂ = 1.128")
    assert "s059" in tokenize("ｓ０５９")


def _stub_retriever():
    chunks = [{"id": i, "text": t} for i, t in enumerate(
        ["配置點 數量", "collocation points per iteration", "aaaa", "bbbb"])]
    model = StubModel()
    return Retriever(chunks, model.encode([c["text"] for c in chunks]), model)


def test_search_multi_single_query_equals_search():
    r = _stub_retriever()
    for method in ["vector", "bm25", "hybrid"]:
        assert r.search_multi(["collocation points"], 3, method) == \
            r.search("collocation points", 3, method)


def test_search_multi_finds_what_either_query_finds():
    r = _stub_retriever()
    # 中文句只對得到第 0 段、英文句只對得到第 1 段；合併後兩段都要在前 2 名
    top = r.search_multi(["配置點", "collocation points"], 2, "bm25")
    assert set(top) == {0, 1}


def test_search_multi_ignores_duplicates_and_empty():
    r = _stub_retriever()
    assert r.search_multi(["collocation", "collocation", ""], 3, "bm25") == \
        r.search("collocation", 3, "bm25")
