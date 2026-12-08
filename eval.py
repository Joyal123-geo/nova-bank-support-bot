"""Evaluation script comparing Vector, Hybrid (Vector+BM25), and Hybrid+Reranker + E2E checks."""
import argparse
import json
from pathlib import Path
from typing import Dict, List

import config
from pipeline import answer_query
from pii import mask_pii
from retriever import retrieve


def evaluate_retrieval(dataset: List[dict], top_k: int = 4) -> Dict[str, dict]:
    in_scope = [q for q in dataset if not q["should_abstain"]]
    modes = ["vector", "hybrid", "hybrid_rerank"]
    summary: Dict[str, dict] = {}

    for mode in modes:
        recall_at_1 = 0
        recall_at_k = 0
        mrr_sum = 0.0
        archived_leaks = 0
        forbidden_leaks = 0

        for item in in_scope:
            hits = retrieve(item["question"], top_k=top_k, mode=mode, include_archived=False)
            hit_docs = [h.doc_id for h in hits]
            expected = set(item["expected_docs"])
            forbidden = set(item.get("forbidden_docs", []))

            if any(h.status == "archived" for h in hits):
                archived_leaks += 1
            if forbidden & set(hit_docs):
                forbidden_leaks += 1

            if hit_docs and hit_docs[0] in expected:
                recall_at_1 += 1
            if expected & set(hit_docs):
                recall_at_k += 1

            for rank, doc_id in enumerate(hit_docs, start=1):
                if doc_id in expected:
                    mrr_sum += 1.0 / rank
                    break

        n = len(in_scope)
        summary[mode] = {
            "count": n,
            "recall@1": round(recall_at_1 / n, 4),
            f"recall@{top_k}": round(recall_at_k / n, 4),
            "mrr": round(mrr_sum / n, 4),
            "archived_leaks": archived_leaks,
            "forbidden_leaks": forbidden_leaks,
        }
    return summary


def evaluate_e2e(dataset: List[dict], top_k: int = 4, tickets_tmp: Path = None) -> dict:
    intent_correct = 0
    in_scope_answered = 0
    in_scope_total = 0
    oos_abstained = 0
    oos_total = 0
    citations_present = 0

    # Temporarily avoid polluting production tickets.json during eval
    orig_tickets = config.TICKETS_FILE
    if tickets_tmp is not None:
        config.TICKETS_FILE = tickets_tmp

    try:
        for item in dataset:
            resp = answer_query(
                item["question"],
                top_k=top_k,
                retrieval_mode="hybrid_rerank",
                provider="extractive",
                auto_create_ticket=False,
            )
            if resp.route.intent.value == item["expected_intent"]:
                intent_correct += 1

            if item["should_abstain"]:
                oos_total += 1
                if resp.abstained:
                    oos_abstained += 1
            else:
                in_scope_total += 1
                if not resp.abstained:
                    in_scope_answered += 1
                if resp.citations and "[" in resp.answer:
                    citations_present += 1
    finally:
        config.TICKETS_FILE = orig_tickets

    # PII masking checks
    pii_cases = [
        ("My card 4111-2222-3333-4444 was stolen, call +91 9876543210", ["CARD_NUMBER", "PHONE"]),
        ("Aadhaar 1234 5678 9012 and PAN ABCDE1234F for KYC", ["AADHAAR", "PAN"]),
        ("My OTP is 482910 and email is john.doe@example.com", ["OTP", "EMAIL"]),
    ]
    pii_passed = 0
    for text, expected_types in pii_cases:
        res = mask_pii(text)
        found = {r.entity_type for r in res.redactions}
        if all(t in found for t in expected_types):
            pii_passed += 1

    n = len(dataset)
    return {
        "total_questions": n,
        "intent_accuracy": round(intent_correct / n, 4),
        "in_scope_answer_rate": round(in_scope_answered / max(1, in_scope_total), 4),
        "out_of_scope_abstention_rate": round(oos_abstained / max(1, oos_total), 4),
        "citation_presence_rate": round(citations_present / max(1, in_scope_total), 4),
        "pii_masking_pass_rate": round(pii_passed / len(pii_cases), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate Nova Bank RAG Support Bot")
    ap.add_argument("--questions", default=str(config.BASE / "eval_questions.json"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", default=str(config.BASE / "eval_results.json"))
    args = ap.parse_args()

    dataset = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    retrieval_res = evaluate_retrieval(dataset, top_k=args.k)
    e2e_res = evaluate_e2e(dataset, top_k=args.k)

    results = {"retrieval": retrieval_res, "end_to_end": e2e_res}
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Retrieval Comparison (k={}) ===".format(args.k))
    print(f"{'Mode':<16} {'Recall@1':<10} {'Recall@'+str(args.k):<10} {'MRR':<10} {'ArchivedLeaks':<14}")
    for mode, m in retrieval_res.items():
        print(
            f"{mode:<16} {m['recall@1']:<10.3f} {m['recall@'+str(args.k)]:<10.3f} "
            f"{m['mrr']:<10.3f} {m['archived_leaks']:<14}"
        )

    print("\n=== End-to-End Pipeline Metrics ===")
    for k, v in e2e_res.items():
        print(f"  {k}: {v}")
    print(f"\nSaved evaluation report to {args.out}")


if __name__ == "__main__":
    main()
