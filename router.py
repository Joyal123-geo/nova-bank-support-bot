"""Intent classification and routing for Nova Bank support queries."""
from dataclasses import dataclass
from enum import Enum
import re


class Intent(str, Enum):
    FRAUD_SECURITY = "fraud_security"
    ACCOUNT_SPECIFIC = "account_specific"
    COMPLAINT_ESCALATION = "complaint_escalation"
    FAQ = "faq"


@dataclass
class RouteResult:
    intent: Intent
    reason: str
    auto_escalate: bool = False
    priority: str = "P3-Normal"
    cannot_access_live_data: bool = False


_FRAUD_PATTERNS = [
    r"\bunauthori[sz]ed\b",
    r"\bfraud\b",
    r"\bscam(med)?\b",
    r"\bphishing\b",
    r"\bvishing\b",
    r"\bsmishing\b",
    r"\bhack(ed)?\b",
    r"\bsuspicious\s+(transaction|message|link|call|sms|email)\b",
    r"\bstolen\b",
    r"\blost\s+(my\s+)?(debit|credit|atm)?\s*card\b",
    r"\bsomeone\s+(took|debited|withdrew|transferred|used)\b",
    r"\bi\s+(didn'?t|did\s+not)\s+(make|do|authori[sz]e)\b",
    r"\bshared\s+(my\s+)?(otp|pin|cvv|password)\b",
    r"\bblock\s+my\s+card\b",
]

_COMPLAINT_PATTERNS = [
    r"\braise\s+a?\s*complaint\b",
    r"\bfile\s+a?\s*complaint\b",
    r"\bmake\s+a?\s*complaint\b",
    r"\bescalat(e|ion)\b",
    r"\bnodal\s+officer\b",
    r"\bombudsman\b",
    r"\bspeak\s+to\s+(a\s+)?(human|agent|manager|supervisor|representative)\b",
    r"\btalk\s+to\s+(a\s+)?(human|agent|manager)\b",
    r"\bcreate\s+(a\s+)?(support\s+)?ticket\b",
    r"\bopen\s+(a\s+)?ticket\b",
    r"\bnot\s+resolved\b",
    r"\bunresolved\b",
    r"\bvery\s+(disappointed|angry|frustrated|unhappy)\b",
]

_ACCOUNT_SPECIFIC_PATTERNS = [
    r"\b(check|what\s+is|show|tell\s+me)\s+(my\s+)?(account\s+)?balance\b",
    r"\bmy\s+(last|recent)?\s*(transaction|statement|emi|loan\s+status|kyc\s+status|refund\s+status|card\s+status|account\s+status)\b",
    r"\bwhy\s+was\s+(my|rs\.?|inr)\b.*\b(deducted|debited|charged)\b",
    r"\bmy\s+money\s+was\s+(debited|deducted|stuck)\b",
    r"\bcheck\s+my\s+(account|refund|application|complaint)\b",
    r"\bupdate\s+my\s+(mobile|phone|address|email|kyc)\b",
    r"\btrack\s+my\s+(card|loan|complaint|application)\b",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def classify_intent(query: str, contains_secret_credential: bool = False) -> RouteResult:
    """Route user query to fraud, complaint escalation, account-specific, or FAQ."""
    q = query.strip()

    if contains_secret_credential or _matches_any(q, _FRAUD_PATTERNS):
        return RouteResult(
            intent=Intent.FRAUD_SECURITY,
            reason="Detected urgent fraud, lost/stolen card, or credential exposure risk.",
            auto_escalate=True,
            priority="P1-Critical",
        )

    if _matches_any(q, _COMPLAINT_PATTERNS):
        return RouteResult(
            intent=Intent.COMPLAINT_ESCALATION,
            reason="User requested complaint filing, escalation, or human support.",
            auto_escalate=True,
            priority="P2-High",
        )

    if _matches_any(q, _ACCOUNT_SPECIFIC_PATTERNS):
        return RouteResult(
            intent=Intent.ACCOUNT_SPECIFIC,
            reason="Query asks for live personal account/transaction data not available to the read-only KB bot.",
            auto_escalate=False,
            priority="P3-Normal",
            cannot_access_live_data=True,
        )

    return RouteResult(
        intent=Intent.FAQ,
        reason="General product, policy, fee, digital banking, or support knowledge query.",
        auto_escalate=False,
        priority="P3-Normal",
    )
