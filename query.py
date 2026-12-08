"""Quick retrieval check. Usage: python query.py "how do I block my card?" [-k 4] [--all] [--mode hybrid_rerank]"""
import argparse

from retriever import retrieve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--all", action="store_true", help="include archived docs")
    ap.add_argument(
        "--mode",
        default="hybrid_rerank",
        choices=["vector", "bm25", "hybrid", "hybrid_rerank"],
        help="retrieval strategy",
    )
    args = ap.parse_args()

    hits = retrieve(args.question, top_k=args.k, mode=args.mode, include_archived=args.all)
    for rank, h in enumerate(hits, 1):
        scores = []
        if h.vector_score is not None:
            scores.append(f"vec={h.vector_score:.3f}")
        if h.bm25_score is not None:
            scores.append(f"bm25={h.bm25_score:.2f}")
        if h.rerank_prob is not None:
            scores.append(f"rerank={h.rerank_prob:.3f}")
        score_str = " ".join(scores)
        print(f"\n#{rank}  {h.chunk_id}  [{h.category}]  {score_str}  status={h.status}")
        print(f"    {h.title}")
        print("    " + h.text.replace("\n", " ")[:200] + "...")


if __name__ == "__main__":
    main()
