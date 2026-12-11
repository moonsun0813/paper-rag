"""三種檢索：向量（餘弦相似度）、BM25（關鍵字）、混合（RRF）。"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

import numpy as np


# ---------- 向量檢索 ----------
def vector_scores(question: str, model, E: np.ndarray) -> np.ndarray:
    q = model.encode([question], normalize_embeddings=True)[0]  # 形狀 (d,)
    return E @ q                                                # 形狀 (N,)，即餘弦相似度


def vector_search(question: str, model, E: np.ndarray, k: int = 3) -> list[int]:
    scores = vector_scores(question, model, E)
    return np.argsort(-scores, kind="stable")[:k].tolist()


# ---------- BM25 ----------
_ASCII_WORD = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")

# 問句常見的功能詞：在英文為主的論文裡它們很少出現，IDF 反而很高，會把檢索帶偏
STOPWORDS = {
    "的", "了", "是", "有", "在", "和", "與", "及", "或", "嗎", "呢", "吧", "什麼", "甚麼",
    "哪", "哪些", "哪個", "哪一個", "幾", "幾種", "多少", "如何", "怎麼", "怎樣", "為什麼",
    "為何", "這篇", "論文", "這個", "那個", "一個", "用", "使用", "會", "要", "可以", "請問",
    "the", "a", "an", "of", "is", "are", "was", "were", "what", "which", "how", "why",
    "does", "do", "did", "in", "on", "for", "to", "and", "or", "with", "by", "this", "that",
}


def tokenize(text: str) -> list[str]:
    """中文用 jieba 斷詞；英文、數字、代號（s059、L2、10-3）保留成完整 token。
    先做 NFKC 正規化：全形轉半形、下標 d₂ → d2，讓「d2」也查得到「d₂」。"""
    import jieba

    jieba.setLogLevel(60)
    text = unicodedata.normalize("NFKC", text)
    tokens = []
    for t in jieba.lcut(text.lower()):
        t = t.strip()
        if not t:
            continue
        if t.isascii():
            tokens += _ASCII_WORD.findall(t)  # 去掉標點，只留英數字詞
        elif re.search(r"\w", t):
            tokens.append(t)
    return [t for t in tokens if t not in STOPWORDS]


def build_bm25(chunks: list[dict]):
    from rank_bm25 import BM25Okapi

    return BM25Okapi([tokenize(c["text"]) for c in chunks])


def bm25_search(question: str, bm25, k: int = 3) -> list[int]:
    scores = bm25.get_scores(tokenize(question))
    return sorted(range(len(scores)), key=lambda i: -scores[i])[:k]


# ---------- 混合：Reciprocal Rank Fusion ----------
def rrf(rankings: list[list[int]], k_const: int = 60) -> list[int]:
    """排第 r 名（從 1 起算）得 1 / (k_const + r) 分，加總後排序。只用排名，不用原始分數。"""
    score: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for r, doc_id in enumerate(ranking, start=1):
            score[doc_id] += 1 / (k_const + r)
    # 同分時以 doc_id 小的優先，讓結果可重現
    return sorted(score, key=lambda d: (-score[d], d))


def hybrid_search(question: str, model, E: np.ndarray, bm25, k: int = 3,
                  pool: int = 20) -> list[int]:
    return rrf([vector_search(question, model, E, pool),
                bm25_search(question, bm25, pool)])[:k]


class Retriever:
    """把切段、向量、BM25 包在一起；method = "vector" | "bm25" | "hybrid"。"""

    def __init__(self, chunks: list[dict], E: np.ndarray | None = None, model=None):
        self.chunks, self.E, self.model = chunks, E, model
        self.bm25 = build_bm25(chunks)

    def search(self, question: str, k: int = 3, method: str = "hybrid") -> list[int]:
        if method == "bm25":
            return bm25_search(question, self.bm25, k)
        if self.E is None or self.model is None:
            raise RuntimeError("向量檢索需要先建立向量索引")
        if method == "vector":
            return vector_search(question, self.model, self.E, k)
        if method == "hybrid":
            return hybrid_search(question, self.model, self.E, self.bm25, k)
        raise ValueError(f"未知的檢索方法：{method}")

    def top_chunks(self, question: str, k: int = 3, method: str = "hybrid") -> list[dict]:
        return [self.chunks[i] for i in self.search(question, k, method)]

    def search_multi(self, queries: list[str], k: int = 3, method: str = "hybrid",
                     pool: int = 20) -> list[int]:
        """同一個問題的多種說法（例如中文原句＋英文翻譯）各自檢索，再用 RRF 合併。

        hybrid 時，每一種說法都會產生「向量」和「BM25」兩個排名，全部一起合併。
        只給一種說法時，結果和 search() 相同。
        """
        queries = list(dict.fromkeys(q for q in queries if q))   # 去掉空字串與重複
        if len(queries) == 1:
            return self.search(queries[0], k, method)
        methods = ["vector", "bm25"] if method == "hybrid" else [method]
        rankings = [self.search(q, pool, m) for q in queries for m in methods]
        return rrf(rankings)[:k]

    def top_chunks_multi(self, queries: list[str], k: int = 3,
                         method: str = "hybrid") -> list[dict]:
        return [self.chunks[i] for i in self.search_multi(queries, k, method)]
