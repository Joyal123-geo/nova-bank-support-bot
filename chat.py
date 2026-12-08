"""Interactive CLI for the Nova Bank RAG customer support bot."""
import argparse

from pipeline import answer_query


def _print_response(resp):
    print("\n" + "=" * 68)
    print(f"Intent: {resp.route.intent.value} | Confidence: {resp.top_confidence:.3f} | Provider: {resp.provider_used}")
    if resp.pii.has_pii:
        kinds = ", ".join(f"{r.entity_type}({r.preview})" for r in resp.pii.redactions)
        print(f"PII Masked: {kinds}")
        print(f"Masked Query: {resp.masked_query}")
    print("-" * 68)
    print(resp.answer)
    if resp.citations:
        print("\nCitations:")
        for c in resp.citations:
            print(f"  - [{c.doc_id}] {c.title} (updated {c.last_updated}, {c.score_summary})")
    print("=" * 68 + "\n")


def main():
    ap = argparse.ArgumentParser(description="Nova Bank RAG Support Bot CLI")
    ap.add_argument("-q", "--question", help="Run a single question and exit")
    ap.add_argument("--mode", default="hybrid_rerank", choices=["vector", "bm25", "hybrid", "hybrid_rerank"])
    ap.add_argument("--provider", default="auto")
    args = ap.parse_args()

    if args.question:
        _print_response(answer_query(args.question, retrieval_mode=args.mode, provider=args.provider))
        return

    print("Nova Bank Support Bot (type 'exit' to quit)")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        _print_response(answer_query(q, retrieval_mode=args.mode, provider=args.provider))


if __name__ == "__main__":
    main()
