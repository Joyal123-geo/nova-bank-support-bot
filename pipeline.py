"""End-to-end Nova Bank RAG customer support pipeline."""
from dataclasses import dataclass, field
from typing import List, Optional

import config
from llm import generate_grounded_answer
from pii import PIIMaskResult, mask_pii
from retriever import RetrievedChunk, retrieve
from router import Intent, RouteResult, classify_intent
from tickets import SupportTicket, create_ticket


@dataclass
class Citation:
    doc_id: str
    title: str
    category: str
    last_updated: str
    score_summary: str


@dataclass
class SupportResponse:
    answer: str
    masked_query: str
    pii: PIIMaskResult
    route: RouteResult
    abstained: bool
    provider_used: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    ticket: Optional[SupportTicket] = None
    top_confidence: float = 0.0


def _compute_confidence(chunks: List[RetrievedChunk]) -> float:
    """Normalized confidence proxy in [0, 1] for retrieval gating."""
    if not chunks:
        return 0.0
    top = chunks[0]
    vec = top.vector_score if top.vector_score is not None else 0.0
    if top.rerank_prob is not None:
        # Blend cross-encoder probability with dense vector cosine similarity
        return round(0.55 * top.rerank_prob + 0.45 * vec, 4)
    return round(vec, 4)


def _passes_confidence_gate(chunks: List[RetrievedChunk]) -> bool:
    if not chunks:
        return False
    best_vec = max((c.vector_score or 0.0) for c in chunks)
    top = chunks[0]
    if top.rerank_prob is not None:
        # Require at least minimal semantic similarity AND non-trivial reranker match
        return best_vec >= config.MIN_VECTOR_SIMILARITY and top.rerank_prob >= config.MIN_RERANK_PROB
    return best_vec >= config.MIN_VECTOR_SIMILARITY


def _build_citations(chunks: List[RetrievedChunk]) -> List[Citation]:
    seen = set()
    citations: List[Citation] = []
    for c in chunks:
        if c.doc_id in seen:
            continue
        seen.add(c.doc_id)
        parts = []
        if c.vector_score is not None:
            parts.append(f"vec={c.vector_score:.3f}")
        if c.bm25_score is not None:
            parts.append(f"bm25={c.bm25_score:.2f}")
        if c.rerank_prob is not None:
            parts.append(f"rerank={c.rerank_prob:.3f}")
        citations.append(
            Citation(
                doc_id=c.doc_id,
                title=c.title,
                category=c.category,
                last_updated=c.last_updated,
                score_summary=", ".join(parts),
            )
        )
    return citations


def _needs_rate_sheet_note(query: str, chunks: List[RetrievedChunk]) -> bool:
    q_low = query.lower()
    if any(k in q_low for k in ("loan", "interest", "emi", "rate", "home loan", "personal loan", "education loan")):
        return True
    return any(c.category == "loans" for c in chunks[:2])


def answer_query(
    raw_query: str,
    top_k: int = config.DEFAULT_TOP_K,
    retrieval_mode: str = "hybrid_rerank",
    provider: str = config.LLM_PROVIDER,
    auto_create_ticket: bool = True,
) -> SupportResponse:
    """Run PII masking -> intent routing -> retrieval -> confidence gate -> grounded generation."""
    pii_res = mask_pii(raw_query)
    route = classify_intent(
        pii_res.masked_text,
        contains_secret_credential=pii_res.contains_secret_credential,
    )

    chunks = retrieve(
        pii_res.masked_text,
        top_k=top_k,
        mode=retrieval_mode,
        include_archived=False,
    )
    confidence = _compute_confidence(chunks)

    # Account-specific queries cannot be answered from static KB alone
    if route.cannot_access_live_data:
        ticket = None
        if auto_create_ticket:
            ticket = create_ticket(
                masked_summary=pii_res.masked_text,
                intent=route.intent.value,
                priority=route.priority,
                category=chunks[0].category if chunks else "accounts",
                notes="Customer requested live account/transaction information.",
            )
        kb_hint = ""
        if chunks and _passes_confidence_gate(chunks):
            kb_hint = f"\n\nRelevant self-service guide: **{chunks[0].title}** (`[{chunks[0].doc_id}]`)."
        answer = (
            "I don't have access to your live Nova Bank account, balance, or personal transaction records "
            "(this assistant only searches general support policies).\n\n"
            f"Please check the **Nova mobile app / Net Banking**, or call **{config.HELPLINE_NUMBER}** (24x7) "
            f"or email **{config.SUPPORT_EMAIL}**."
            + kb_hint
            + (f"\n\nSupport ticket **{ticket.ticket_id}** has been logged for follow-up." if ticket else "")
        )
        return SupportResponse(
            answer=answer,
            masked_query=pii_res.masked_text,
            pii=pii_res,
            route=route,
            abstained=False,
            provider_used="router-guardrail",
            chunks=chunks,
            citations=_build_citations(chunks[:2]) if chunks else [],
            ticket=ticket,
            top_confidence=confidence,
        )

    # Confidence gate ("I don't know" threshold)
    if not _passes_confidence_gate(chunks):
        ticket = None
        if route.auto_escalate and auto_create_ticket:
            ticket = create_ticket(
                masked_summary=pii_res.masked_text,
                intent=route.intent.value,
                priority=route.priority,
                category="general",
                notes="Auto-escalated low-confidence urgent/complaint query.",
            )
        answer = (
            "I don't have enough verified information in the Nova Bank knowledge base to answer that reliably. "
            "Rather than guessing, please reach out to our support team:\n"
            f"- **Helpline (24x7)**: {config.HELPLINE_NUMBER}\n"
            f"- **Email**: {config.SUPPORT_EMAIL}"
            + (f"\n\nSupport ticket **{ticket.ticket_id}** (`{ticket.priority}`) has been created." if ticket else "")
        )
        return SupportResponse(
            answer=answer,
            masked_query=pii_res.masked_text,
            pii=pii_res,
            route=route,
            abstained=True,
            provider_used="confidence-gate",
            chunks=chunks,
            citations=[],
            ticket=ticket,
            top_confidence=confidence,
        )

    # Grounded generation
    answer, provider_used = generate_grounded_answer(pii_res.masked_text, chunks, provider=provider)

    # Guardrail 1: Secret credential warning
    if pii_res.contains_secret_credential:
        answer = (
            "⚠️ **Security Warning**: Never share your OTP, PIN, CVV, or password with anyone — including "
            "Nova Bank staff. Your sensitive input was automatically redacted. If you shared credentials with "
            f"someone else, block your card immediately and call **{config.HELPLINE_NUMBER}**.\n\n" + answer
        )

    # Guardrail 2: Urgent fraud header + auto-ticket
    ticket = None
    if route.auto_escalate and auto_create_ticket:
        ticket = create_ticket(
            masked_summary=pii_res.masked_text,
            intent=route.intent.value,
            priority=route.priority,
            category=chunks[0].category if chunks else "security",
            notes=route.reason,
        )

    if route.intent == Intent.FRAUD_SECURITY and not pii_res.contains_secret_credential:
        answer = (
            f"🚨 **Urgent Security Action**: Call **{config.HELPLINE_NUMBER}** (24x7) immediately to block your card/UPI, "
            f"and report cyber fraud at **cybercrime.gov.in** or **{config.CYBERCRIME_HELPLINE}** `[sec-002]`.\n\n"
            + answer
        )

    if ticket:
        answer += f"\n\n🎫 **Support Ticket Created**: `{ticket.ticket_id}` (Priority: `{ticket.priority}`, Status: `{ticket.status}`)"

    # Guardrail 3: Rate-sensitive note for loan docs (per nova-bank-kb README)
    if _needs_rate_sheet_note(pii_res.masked_text, chunks) and "official rate sheet" not in answer.lower():
        answer += "\n\n*Note: Nova Bank is fictional and interest rates change from time to time — please verify the latest figures on the official rate sheet.*"

    return SupportResponse(
        answer=answer,
        masked_query=pii_res.masked_text,
        pii=pii_res,
        route=route,
        abstained=False,
        provider_used=provider_used,
        chunks=chunks,
        citations=_build_citations(chunks),
        ticket=ticket,
        top_confidence=confidence,
    )
