"""Unit and integration tests for Nova Bank RAG support bot."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from pii import mask_pii
from pipeline import answer_query
from retriever import retrieve
from router import Intent, classify_intent
from tickets import create_ticket, list_tickets, update_ticket_status


def test_pii_masking_preserves_bank_helpline_and_redacts_secrets():
    text = (
        "Call 1800-123-4567? My card 4111 2222 3333 4444, Aadhaar 1234-5678-9012, "
        "PAN ABCDE1234F, phone +91 9876543210, email alice@example.com, OTP is 654321."
    )
    res = mask_pii(text)
    assert "1800-123-4567" in res.masked_text
    assert "4111 2222 3333 4444" not in res.masked_text
    assert "1234-5678-9012" not in res.masked_text
    assert "ABCDE1234F" not in res.masked_text
    assert "9876543210" not in res.masked_text
    assert "alice@example.com" not in res.masked_text
    assert "654321" not in res.masked_text
    assert res.contains_secret_credential is True


def test_intent_routing():
    assert classify_intent("Someone made an unauthorised transaction on my card").intent == Intent.FRAUD_SECURITY
    assert classify_intent("I want to raise a complaint and escalate to Nodal Officer").intent == Intent.COMPLAINT_ESCALATION
    assert classify_intent("Check my account balance please").intent == Intent.ACCOUNT_SPECIFIC
    assert classify_intent("What is the UPI daily limit?").intent == Intent.FAQ


def test_tickets_crud(tmp_path):
    tfile = tmp_path / "tickets.json"
    t = create_ticket("Test masked issue", intent="fraud_security", priority="P1-Critical", tickets_path=tfile)
    assert t.ticket_id.startswith("NOVA-")
    assert len(list_tickets(tfile)) == 1
    updated = update_ticket_status(t.ticket_id, "RESOLVED", tickets_path=tfile)
    assert updated is not None and updated.status == "RESOLVED"


def test_archived_doc_filtered_out():
    hits = retrieve("debit card annual fee charges schedule 2026", top_k=4, mode="hybrid_rerank")
    doc_ids = [h.doc_id for h in hits]
    assert "fee-001" in doc_ids
    assert "fee-002" not in doc_ids
    assert all(h.status == "active" for h in hits)


def test_pipeline_abstain_on_out_of_scope():
    resp = answer_query("Does Nova Bank offer Bitcoin custody?", provider="extractive", auto_create_ticket=False)
    assert resp.abstained is True
    assert config.HELPLINE_NUMBER in resp.answer


def test_pipeline_loan_includes_rate_sheet_disclaimer():
    resp = answer_query("What is the personal loan interest rate?", provider="extractive", auto_create_ticket=False)
    assert resp.abstained is False
    assert "official rate sheet" in resp.answer.lower()
    assert any(c.doc_id == "loan-001" for c in resp.citations)
