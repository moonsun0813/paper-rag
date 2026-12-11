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


def evaluate(retriever, questions, method: str, ks=(1, 3, 5), queries_for=None) -> dict:
    """queries_for(question) 回傳「實際拿去檢索的句子」清單；預設只用原句。"""
    queries_for = queries_for or (lambda question: [question])
    # 每題只檢索一次（取最大的 k），再從同一個排名算各項指標
    kmax = max(max(ks), 10)
    rankings = {q["question"]: retriever.search_multi(queries_for(q["question"]), kmax, method)
                for q in questions}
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


# ---------- 翻譯實驗 ----------
TRANSLATIONS = HERE / "translations.json"


def load_translations(path: str | Path = TRANSLATIONS) -> dict[str, str]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def translate_all(questions, translate_fn, path: str | Path = TRANSLATIONS) -> dict[str, str]:
    """只翻譯「還沒翻過」的題目，結果存檔。
    存檔的好處：重跑評測不用再呼叫 LLM（不花錢），而且每次用的翻譯都一樣，結果才能比較。"""
    cache = load_translations(path)
    todo = [q["question"] for q in questions if q["question"] not in cache]
    for i, question in enumerate(todo, start=1):
        cache[question] = translate_fn(question)
        print(f"  翻譯 {i}/{len(todo)}：{question} → {cache[question]}")
    if todo:
        Path(path).write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache


QUERY_MODES = {   # 名稱：要拿哪些句子去檢索
    "中文原句": lambda q, tr: [q],
    "英文翻譯": lambda q, tr: [tr[q]],
    "原句＋翻譯": lambda q, tr: [q, tr[q]],
}


def run_translation_experiment(source: str, questions, size: int = 400, overlap: int = 50,
                               detail: bool = False) -> None:
    from rag.generate import translate_query

    tr = translate_all(questions, translate_query)
    r = load_retriever(source, size=size, overlap=overlap)
    print(f"\n翻譯實驗（size {size} / overlap {overlap}）\n")
    print("| 方法 | 檢索句 | Recall@1 | Recall@3 | Recall@5 | MRR | 跨語言題 Recall@3 |")
    print("|---|---|---|---|---|---|---|")
    for method in ["vector", "bm25", "hybrid"]:
        for mode, make in QUERY_MODES.items():
            m = evaluate(r, questions, method, queries_for=lambda q, make=make: make(q, tr))
            print(f"| {LABEL[method]} | {mode} | {m['R@1']:.2f} | {m['R@3']:.2f} | "
                  f"{m['R@5']:.2f} | {m['MRR']:.2f} | {m.get('cross_R@3', float('nan')):.2f} |")
    if detail:   # 逐題比較：混合檢索，原句 vs 原句＋翻譯，答案排第幾名
        print("\n| 題目 | 英文翻譯 | 原句 | 原句＋翻譯 |\n|---|---|---|---|")
        for q in questions:
            ranks = []
            for mode in ["中文原句", "原句＋翻譯"]:
                ranking = r.search_multi(QUERY_MODES[mode](q["question"], tr), 20, "hybrid")
                ranks.append(first_hit_rank(q, ranking, r.chunks) or "—")
            print(f"| {q['question']} | {tr[q['question']]} | {ranks[0]} | {ranks[1]} |")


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
    ap.add_argument("--translate", action="store_true",
                    help="翻譯實驗：比較中文原句、英文翻譯、兩者合併（第一次會呼叫 LLM 翻譯）")
    ap.add_argument("--detail", action="store_true", help="搭配 --translate，逐題列出排名")
    args = ap.parse_args()

    questions = load_questions(args.qa)
    if args.translate:
        run_translation_experiment(args.source, questions, detail=args.detail)
        return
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
