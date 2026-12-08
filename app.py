"""Streamlit UI for Nova Bank RAG Customer Support Bot."""
import streamlit as st

import config
from llm import detect_active_provider
from pipeline import answer_query
from tickets import create_ticket, list_tickets, update_ticket_status

st.set_page_config(
    page_title="Nova Bank AI Support",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 Nova Bank Customer Support Assistant")
st.caption("Fictional bank RAG assistant • Hybrid Search (Chroma + BM25) + Cross-Encoder Reranking • PII Guardrails")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Pipeline Settings")
    retrieval_mode = st.selectbox(
        "Retrieval Mode",
        ["hybrid_rerank", "hybrid", "vector", "bm25"],
        index=0,
        help="hybrid_rerank combines dense vector search, BM25, RRF fusion, and cross-encoder reranking.",
    )
    top_k = st.slider("Top-K Context Chunks", min_value=2, max_value=8, value=config.DEFAULT_TOP_K)
    provider_choice = st.selectbox(
        "LLM Provider",
        ["auto", "extractive", "openai", "anthropic", "gemini", "ollama"],
        index=0,
    )
    resolved_provider = detect_active_provider(provider_choice)
    st.info(f"Active generator: **{resolved_provider}**")

    auto_ticket = st.checkbox("Auto-create ticket for fraud / escalation", value=True)

    st.divider()
    st.subheader("Quick Test Prompts")
    samples = [
        "What is the debit card annual fee in 2026?",
        "What are the personal loan eligibility criteria and interest rates?",
        "Someone used my card 4111-2222-3333-4444 for an unauthorised transaction!",
        "Check my account balance for A/C 123456789012",
        "I want to escalate an unresolved complaint to the Nodal Officer",
        "Does Nova Bank offer Bitcoin custody?",
    ]
    for idx, sample in enumerate(samples):
        if st.button(sample[:52] + ("..." if len(sample) > 52 else ""), key=f"sample_{idx}", use_container_width=True):
            st.session_state["pending_prompt"] = sample

tab_chat, tab_tickets = st.tabs(["💬 Support Chat", "🎫 Support Tickets"])

with tab_chat:
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                meta = msg["meta"]
                cols = st.columns(3)
                cols[0].caption(f"Intent: `{meta['intent']}`")
                cols[1].caption(f"Confidence: `{meta['confidence']:.3f}`")
                cols[2].caption(f"Generator: `{meta['provider']}`")
                if meta.get("pii_masked"):
                    st.warning(f"PII redacted before processing: {meta['pii_masked']}")
                if meta.get("citations"):
                    with st.expander("Sources & Retrieval Scores"):
                        for c in meta["citations"]:
                            st.markdown(
                                f"- **[{c['doc_id']}] {c['title']}** "
                                f"(`{c['category']}`, updated `{c['last_updated']}`) — _{c['score_summary']}_"
                            )
                if not meta.get("ticket_id"):
                    if st.button("Escalate / Create Support Ticket", key=f"escalate_{i}"):
                        t = create_ticket(
                            masked_summary=meta["masked_query"],
                            intent=meta["intent"],
                            priority="P2-High",
                            category=meta["citations"][0]["category"] if meta.get("citations") else "general",
                            notes="Manual user escalation from chat UI.",
                        )
                        meta["ticket_id"] = t.ticket_id
                        st.success(f"Created support ticket `{t.ticket_id}`")

    prompt = st.chat_input("Ask Nova Bank support a question...")
    if "pending_prompt" in st.session_state:
        prompt = st.session_state.pop("pending_prompt")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Searching Nova Bank knowledge base..."):
            resp = answer_query(
                prompt,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                provider=provider_choice,
                auto_create_ticket=auto_ticket,
            )

        pii_summary = (
            ", ".join(f"{r.entity_type} ({r.preview})" for r in resp.pii.redactions)
            if resp.pii.has_pii
            else ""
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": resp.answer,
                "meta": {
                    "intent": resp.route.intent.value,
                    "confidence": resp.top_confidence,
                    "provider": resp.provider_used,
                    "pii_masked": pii_summary,
                    "masked_query": resp.masked_query,
                    "ticket_id": resp.ticket.ticket_id if resp.ticket else None,
                    "citations": [
                        {
                            "doc_id": c.doc_id,
                            "title": c.title,
                            "category": c.category,
                            "last_updated": c.last_updated,
                            "score_summary": c.score_summary,
                        }
                        for c in resp.citations
                    ],
                },
            }
        )
        st.rerun()

with tab_tickets:
    st.subheader("Mock Support Tickets")
    tickets = list_tickets()
    if not tickets:
        st.info("No support tickets yet. Fraud alerts, complaint escalations, and account-specific requests log tickets here.")
    else:
        for t in tickets:
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
                c1.markdown(f"**{t.ticket_id}** (`{t.intent}`)")
                c2.markdown(f"Priority: `{t.priority}`")
                c3.markdown(f"Status: `{t.status}`")
                if t.status == "OPEN":
                    if c4.button("Mark Resolved", key=f"resolve_{t.ticket_id}"):
                        update_ticket_status(t.ticket_id, "RESOLVED")
                        st.rerun()
                st.caption(f"Created: {t.created_at} • Category: {t.category}")
                st.write(t.summary)
                if t.notes:
                    st.caption(f"Notes: {t.notes}")
