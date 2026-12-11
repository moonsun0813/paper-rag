"""終端機問答：python ask.py [--method hybrid|vector|bm25] [--k 3] [--translate]"""
import argparse

from rag.chunking import cite
from rag.generate import answer, needs_translation, translate_query
from rag.pipeline import load_retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data")
    ap.add_argument("--method", default="hybrid", choices=["hybrid", "vector", "bm25"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--translate", action="store_true",
                    help="中文問題先翻成英文，原句和翻譯一起檢索（每題多一次 LLM 呼叫）")
    args = ap.parse_args()

    retriever = load_retriever(args.source, with_vectors=args.method != "bm25")
    print(f"已載入 {len(retriever.chunks)} 段。輸入問題（空白行離開）。")
    while (q := input("\n問題> ").strip()):
        queries = [q]
        if args.translate and needs_translation(q):
            queries.append(translate_query(q))
            print(f"（英文檢索句：{queries[1]}）")
        chunks = retriever.top_chunks_multi(queries, args.k, args.method)
        print("\n" + answer(q, chunks))
        print("\n出處：")
        for i, c in enumerate(chunks, start=1):
            print(f"  [{i}] {cite(c)}：{c['text'][:50]}…")


if __name__ == "__main__":
    main()
