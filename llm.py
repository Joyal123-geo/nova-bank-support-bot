"""Configurable grounded answer generation with OpenAI, Anthropic, Gemini, Ollama, or offline extractive fallback."""
import os
import re
from typing import List, Tuple
import requests

import config
from retriever import RetrievedChunk

SYSTEM_PROMPT = """You are Nova Bank's helpful AI customer support assistant.
Nova Bank is a fictional bank; treat the provided knowledge base articles as the sole source of truth.

Strict rules:
1. Answer ONLY using facts explicitly stated in the <context> passages below. Do NOT invent fees, interest rates, limits, or policies.
2. Cite the document ID in square brackets for every factual claim, e.g. [fee-001] or [card-002].
3. If the context does not contain enough information to answer the question, say clearly that you don't have enough verified information and advise contacting Nova Bank at 1800-123-4567 or care@novabank.example.
4. Never ask the customer for their OTP, PIN, CVV, card number, or password.
5. Keep the answer concise, structured, and easy to follow."""


def _format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(
            f"<doc id=\"{c.doc_id}\" title=\"{c.title}\" category=\"{c.category}\" "
            f"last_updated=\"{c.last_updated}\" status=\"{c.status}\">\n{c.text}\n</doc>"
        )
    return "\n\n".join(blocks)


def _ollama_reachable() -> bool:
    try:
        r = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=0.4)
        return r.status_code == 200
    except Exception:
        return False


def detect_active_provider(preferred: str = config.LLM_PROVIDER) -> str:
    """Resolve which LLM provider will be used."""
    pref = (preferred or "auto").lower()
    if pref != "auto":
        return pref
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    if _ollama_reachable():
        return "ollama"
    return "extractive"


def _call_openai(user_prompt: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": config.OPENAI_MODEL,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def _call_anthropic(user_prompt: str) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        json={
            "model": config.ANTHROPIC_MODEL,
            "max_tokens": 600,
            "temperature": 0.1,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        },
        timeout=30,
    )
    r.raise_for_status()
    parts = r.json().get("content", [])
    return "".join(p.get("text", "") for p in parts).strip()


def _call_gemini(user_prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{config.GEMINI_MODEL}:generateContent?key={api_key}"
    )
    r = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        json={
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 600},
        },
        timeout=30,
    )
    r.raise_for_status()
    candidates = r.json().get("candidates", [])
    parts = candidates[0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip()


def _call_ollama(user_prompt: str) -> str:
    r = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        json={
            "model": config.OLLAMA_MODEL,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def _extractive_fallback(query: str, chunks: List[RetrievedChunk]) -> str:
    """Deterministic grounded synthesizer when no external LLM API is configured."""
    if not chunks:
        return (
            "I don't have verified information on this in the Nova Bank knowledge base. "
            f"Please contact Nova Bank support at {config.HELPLINE_NUMBER} (24x7) or {config.SUPPORT_EMAIL}."
        )

    q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    stop = {"the", "is", "are", "a", "an", "to", "for", "of", "in", "on", "my", "how", "what", "can", "i", "do", "and", "or"}
    q_terms = q_tokens - stop or q_tokens

    # Focus on the highest-scoring 2 chunks (preferring unique doc_ids)
    seen_docs = set()
    top_chunks: List[RetrievedChunk] = []
    for c in chunks:
        if c.doc_id not in seen_docs:
            seen_docs.add(c.doc_id)
            top_chunks.append(c)
        if len(top_chunks) >= 2:
            break

    lines_out: List[str] = []
    primary = top_chunks[0]
    lines_out.append(f"Based on **{primary.title}** (`[{primary.doc_id}]`):")

    # Extract body lines (skip the prepended title line)
    body_lines = []
    for idx, c in enumerate(top_chunks):
        raw_lines = [ln.strip() for ln in c.text.splitlines() if ln.strip()]
        # Drop the title line prepended during ingest
        if raw_lines and raw_lines[0].lower() == c.title.lower():
            raw_lines = raw_lines[1:]
        for ln in raw_lines:
            # Keep markdown table rows together or score individual lines
            ln_tokens = set(re.findall(r"[a-z0-9]+", ln.lower()))
            overlap = len(q_terms & ln_tokens)
            # Prioritize primary chunk and lines with query overlap
            score = (10 if idx == 0 else 4) + overlap * 3
            body_lines.append((score, idx, c.doc_id, ln))

    # If the primary chunk contains a markdown table, include the relevant lines cleanly
    selected = []
    has_table = any(ln.startswith("|") for _, idx, _, ln in body_lines if idx == 0)
    if has_table:
        for _, idx, doc_id, ln in body_lines:
            if idx == 0:
                selected.append((doc_id, ln))
    else:
        # Keep top lines preserving original order within primary + high-overlap secondary lines
        primary_lines = [(doc_id, ln) for _, idx, doc_id, ln in body_lines if idx == 0][:6]
        secondary_lines = [
            (doc_id, ln)
            for sc, idx, doc_id, ln in sorted(body_lines, key=lambda x: x[0], reverse=True)
            if idx > 0 and sc >= 7
        ][:2]
        selected = primary_lines + secondary_lines

    for doc_id, ln in selected:
        if ln.startswith("|") or ln.startswith("-") or re.match(r"^\d+\.", ln):
            lines_out.append(ln if ln.startswith("|") else f"{ln} [{doc_id}]")
        else:
            lines_out.append(f"- {ln} [{doc_id}]")

    if has_table:
        lines_out.append(f"\nSource: [{primary.doc_id}] {primary.title}")

    return "\n".join(lines_out)


def generate_grounded_answer(
    masked_query: str,
    chunks: List[RetrievedChunk],
    provider: str = config.LLM_PROVIDER,
) -> Tuple[str, str]:
    """Generate a grounded answer and return (answer_text, provider_used)."""
    active = detect_active_provider(provider)
    context_str = _format_context(chunks)
    user_prompt = (
        f"<context>\n{context_str}\n</context>\n\n"
        f"Customer question: {masked_query}\n\n"
        "Answer using ONLY the context above and include [doc_id] citations."
    )

    if active == "extractive":
        return _extractive_fallback(masked_query, chunks), "extractive (offline grounded)"

    dispatch = {
        "openai": _call_openai,
        "anthropic": _call_anthropic,
        "gemini": _call_gemini,
        "ollama": _call_ollama,
    }
    fn = dispatch.get(active)
    if fn is None:
        return _extractive_fallback(masked_query, chunks), "extractive (offline grounded)"

    try:
        return fn(user_prompt), active
    except Exception as exc:
        fallback = _extractive_fallback(masked_query, chunks)
        return fallback, f"extractive (fallback after {active} error: {type(exc).__name__})"
