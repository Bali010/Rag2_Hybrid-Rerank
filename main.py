"""Command line interface for the Hybrid RAG system (BM25 + dense + RRF + re-ranking).

  python main.py ingest                      # load -> chunk -> embed -> index
  python main.py ask "What is HNSW?"         # retrieve (hybrid) + generate one answer
  python main.py chat                        # interactive question loop
  python main.py evaluate                    # compare BM25 / dense / hybrid / hybrid+rerank
  python main.py demo                        # full demo on the sample questions
"""
import argparse
import json

from src.evaluate import run_ablation
from src.pipeline import HybridRAG, ingest

DOCS = "data/documents"
INDEX = "index"
EVAL_FILE = "data/eval_questions.json"


def show(result: dict) -> None:
    print(f"\nQ: {result['question']}")
    print("-" * 70)
    t = result["trace"]
    print(f"  BM25 top     : {t['bm25'][:3]}")
    print(f"  Dense top    : {t['dense'][:3]}")
    print(f"  After RRF    : {t['fused'][:3]}")
    print(f"  After rerank : {t['reranked']}")
    print("-" * 70)
    for i, c in enumerate(result["contexts"], start=1):
        print(f"  [{i}] {c['chunk_id']} (rerank={c['rerank_score']:.2f})  {c['text'][:140]}...")
    print("-" * 70)
    print(f"A: {result['answer']}\n")


def cmd_ingest(args):
    s = ingest(DOCS, INDEX, args.chunk_size, args.overlap)
    print(f"Indexed {s['documents']} documents -> {s['chunks']} chunks "
          f"(vector dimension {s['dimension']}). Saved to ./{INDEX}/")


def cmd_ask(args):
    show(HybridRAG(INDEX, args.backend).ask(args.question, args.k))


def cmd_chat(args):
    rag = HybridRAG(INDEX, args.backend)
    print("Hybrid RAG chat. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        show(rag.ask(q, args.k))


def cmd_evaluate(args):
    rag = HybridRAG(INDEX, "extractive")
    results = run_ablation(rag, EVAL_FILE, args.k)
    print(f"\n{'Strategy':<20}{'Hit@' + str(args.k):>8}{'MRR':>8}")
    print("-" * 36)
    for name, m in results.items():
        print(f"{name:<20}{m['hit_rate']:>8.2f}{m['mrr']:>8.2f}")


def cmd_demo(args):
    rag = HybridRAG(INDEX, args.backend)
    with open(EVAL_FILE, encoding="utf-8") as f:
        for item in json.load(f):
            show(rag.ask(item["question"], args.k))


def main():
    parser = argparse.ArgumentParser(description="Hybrid RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="build the BM25 + vector index")
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--overlap", type=int, default=25)
    p.set_defaults(func=cmd_ingest)

    for name, func in [("ask", cmd_ask), ("chat", cmd_chat), ("evaluate", cmd_evaluate), ("demo", cmd_demo)]:
        p = sub.add_parser(name)
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--k", type=int, default=3, help="final number of chunks")
        p.add_argument("--backend", choices=["hf", "anthropic", "extractive"], default="hf")
        p.set_defaults(func=func)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
