"""檢索評測：Recall@k 與 MRR。不呼叫 LLM，不花錢、結果固定，可放進 CI。

用法：
  python -m eval.run_eval                       # 跑完整對照實驗表
  python -m eval.run_eval --methods bm25        # 只跑 BM25（不需下載向量化模型）
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rag.pipeline import load_retriever

HERE = Path(__file__).parent


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def is_hit(chunk_text: str, evidence: str) -> bool:
    return norm(evidence) in norm(chunk_text)


def load_questions(path: str | Path = HERE / "qa.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_hit_rank(question: dict, ranking: list[int], chunks: list[dict]) -> int | None:
    for r, i in enumerate(ranking, start=1):
        if is_hit(chunks[i]["text"], question["evidence"]):
            return r
    return None


def recall_at_k(questions, search_fn, chunks, k: int) -> float:
    """前 k 名中至少有一段包含 evidence 的題目比例。"""
    hits = sum(first_hit_rank(q, search_fn(q["question"], k), chunks) is not None
               for q in questions)
    return hits / len(questions)


def mrr(questions, search_fn, chunks, k: int = 10) -> float:
    """第一個命中段落排第 r 名得 1/r 分（前 k 名內），沒命中得 0，再取平均。"""
    total = 0.0
    for q in questions:
        r = first_hit_rank(q, search_fn(q["question"], k), chunks)
        total += 1 / r if r else 0.0
    return total / len(questions)


_CJK = re.compile(r"[\u4e00-\u9fff]")


def is_cross_lingual(q: dict) -> bool:
    """中文問題、但 evidence 是英文原文（論文本文是英文）。"""
    return bool(_CJK.search(q["question"])) and not _CJK.search(q["evidence"])


def evaluate(retriever, questions, method: str, ks=(1, 3, 5)) -> dict:
    # 每題只檢索一次（取最大的 k），再從同一個排名算各項指標
    kmax = max(max(ks), 10)
    rankings = {q["question"]: retriever.search(q["question"], kmax, method) for q in questions}
    fn = lambda question, k: rankings[question][:k]  # noqa: E731
    out = {f"R@{k}": recall_at_k(questions, fn, retriever.chunks, k) for k in ks}
    out["MRR"] = mrr(questions, fn, retriever.chunks, kmax)
    cross = [q for q in questions if is_cross_lingual(q)]
    if cross:
        out["cross_R@3"] = recall_at_k(cross, fn, retriever.chunks, 3)
    return out


def coverage(retriever, questions) -> list[str]:
    """回傳在所有段落裡都找不到 evidence 的題目（標記有誤或跨頁）。"""
    return [q["question"] for q in questions
            if not any(is_hit(c["text"], q["evidence"]) for c in retriever.chunks)]


CONFIGS = [  # (方法, size, overlap)：一次只改一個因素
    ("vector", 200, 50), ("vector", 400, 50), ("vector", 800, 50),
    ("bm25", 200, 50), ("bm25", 400, 50), ("bm25", 800, 50),
    ("hybrid", 400, 50),
]
LABEL = {"vector": "向量", "bm25": "BM25", "hybrid": "混合（RRF）"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data")
    ap.add_argument("--qa", default=str(HERE / "qa.jsonl"))
    ap.add_argument("--methods", nargs="*", default=["vector", "bm25", "hybrid"])
    args = ap.parse_args()

    questions = load_questions(args.qa)
    n_cross = sum(map(is_cross_lingual, questions))
    print(f"{len(questions)} 題（其中 {n_cross} 題是「中文問題、英文原文」的跨語言題）\n")
    print("| 設定 | Recall@1 | Recall@3 | Recall@5 | MRR | 跨語言題 Recall@3 |")
    print("|---|---|---|---|---|---|")
    for method, size, overlap in CONFIGS:
        if method not in args.methods:
            continue
        r = load_retriever(args.source, size=size, overlap=overlap,
                           with_vectors=method != "bm25")
        missing = coverage(r, questions)
        m = evaluate(r, questions, method)
        print(f"| {LABEL[method]}，size {size} / overlap {overlap} | "
              f"{m['R@1']:.2f} | {m['R@3']:.2f} | {m['R@5']:.2f} | {m['MRR']:.2f} | "
              f"{m.get('cross_R@3', float('nan')):.2f} |")
        if missing:
            print(f"  ⚠ 有 {len(missing)} 題的 evidence 不在任何段落裡：{missing}")


if __name__ == "__main__":
    main()
