"""PII detection and masking for customer queries before LLM calls or ticket logging."""
from dataclasses import dataclass, field
import re
from typing import List

import config


@dataclass
class PIIRedaction:
    entity_type: str
    preview: str


@dataclass
class PIIMaskResult:
    masked_text: str
    redactions: List[PIIRedaction] = field(default_factory=list)
    contains_secret_credential: bool = False

    @property
    def has_pii(self) -> bool:
        return len(self.redactions) > 0


# Order matters: more specific patterns run before broader digit patterns.
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_AADHAAR_GROUPED_RE = re.compile(r"(?<!\d)\d{4}[-\s]\d{4}[-\s]\d{4}(?!\d)")
_AADHAAR_LABELED_RE = re.compile(r"(?i)\b(aadhaar|aadhar|uid)\s*(?:no\.?|number|#|:)?\s*(\d{12})\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_NUMERIC_SECRET_RE = re.compile(
    r"(?i)\b(otp|m?pin|upi\s*pin|atm\s*pin|cvv|cvc)\s*(?:is|=|:|#|-)?\s*(\d{3,8})\b"
)
_PASSWORD_SECRET_RE = re.compile(
    r"(?i)\b(password)\s*(?:is|=|:)\s*([A-Za-z0-9@#$%!&*]{4,24})\b"
)
_ACCOUNT_LABELED_RE = re.compile(
    r"(?i)\b(a/c|acct|account)\s*(?:no\.?|number|#|:)?\s*(\d{9,18})\b"
)
_STANDALONE_LONG_DIGITS_RE = re.compile(r"\b\d{11,18}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)")

_SAFE_NUMBERS = {
    config.HELPLINE_NUMBER.replace("-", ""),
    config.CYBERCRIME_HELPLINE,
    "56767",
}


def _mask_preview(raw: str) -> str:
    digits_or_chars = re.sub(r"\s+", "", raw)
    if len(digits_or_chars) <= 4:
        return "****"
    return f"***{digits_or_chars[-4:]}"


def mask_pii(text: str) -> PIIMaskResult:
    """Redact sensitive banking/personal identifiers from user input."""
    redactions: List[PIIRedaction] = []
    contains_secret = False
    masked = text

    # 1. Explicit secrets (numeric OTP/PIN/CVV and assigned passwords)
    def _sub_secret(m: re.Match) -> str:
        nonlocal contains_secret
        label = m.group(1)
        contains_secret = True
        redactions.append(PIIRedaction(entity_type=label.upper().replace(" ", "_"), preview="****"))
        return f"{label} [SECRET_REDACTED]"

    masked = _NUMERIC_SECRET_RE.sub(_sub_secret, masked)
    masked = _PASSWORD_SECRET_RE.sub(_sub_secret, masked)

    # 2. Email addresses (preserve official Nova Bank email)
    def _sub_email(m: re.Match) -> str:
        val = m.group(0)
        if val.lower() == config.SUPPORT_EMAIL.lower():
            return val
        redactions.append(PIIRedaction(entity_type="EMAIL", preview=_mask_preview(val)))
        return "[EMAIL_REDACTED]"

    masked = _EMAIL_RE.sub(_sub_email, masked)

    # 3. PAN numbers
    def _sub_pan(m: re.Match) -> str:
        val = m.group(0)
        redactions.append(PIIRedaction(entity_type="PAN", preview=_mask_preview(val)))
        return "[PAN_REDACTED]"

    masked = _PAN_RE.sub(_sub_pan, masked)

    # 4. Payment card numbers (13-19 digits, spaced or hyphenated or contiguous) before 12-digit Aadhaar
    def _sub_card(m: re.Match) -> str:
        val = m.group(0)
        digits = re.sub(r"\D", "", val)
        if not (13 <= len(digits) <= 19) or digits in _SAFE_NUMBERS:
            return val
        redactions.append(PIIRedaction(entity_type="CARD_NUMBER", preview=_mask_preview(digits)))
        return "[CARD_REDACTED]"

    masked = _CARD_RE.sub(_sub_card, masked)

    # 5. Labeled Aadhaar
    def _sub_aadhaar_labeled(m: re.Match) -> str:
        redactions.append(PIIRedaction(entity_type="AADHAAR", preview=_mask_preview(m.group(2))))
        return f"{m.group(1)} [AADHAAR_REDACTED]"

    masked = _AADHAAR_LABELED_RE.sub(_sub_aadhaar_labeled, masked)

    # 6. Grouped 12-digit Aadhaar (e.g. 1234 5678 9012)
    def _sub_aadhaar_grouped(m: re.Match) -> str:
        val = m.group(0)
        digits = re.sub(r"\D", "", val)
        if digits in _SAFE_NUMBERS:
            return val
        redactions.append(PIIRedaction(entity_type="AADHAAR", preview=_mask_preview(digits)))
        return "[AADHAAR_REDACTED]"

    masked = _AADHAAR_GROUPED_RE.sub(_sub_aadhaar_grouped, masked)

    # 7. Labeled account numbers
    def _sub_account_labeled(m: re.Match) -> str:
        redactions.append(PIIRedaction(entity_type="ACCOUNT_NUMBER", preview=_mask_preview(m.group(2))))
        return f"{m.group(1)} [ACCOUNT_REDACTED]"

    masked = _ACCOUNT_LABELED_RE.sub(_sub_account_labeled, masked)

    # 8. Indian phone numbers
    def _sub_phone(m: re.Match) -> str:
        val = m.group(0)
        digits = re.sub(r"\D", "", val)
        if digits in _SAFE_NUMBERS:
            return val
        redactions.append(PIIRedaction(entity_type="PHONE", preview=_mask_preview(digits)))
        return "[PHONE_REDACTED]"

    masked = _PHONE_RE.sub(_sub_phone, masked)

    # 9. Any remaining standalone 11-18 digit identifier (likely account number)
    def _sub_long_digits(m: re.Match) -> str:
        val = m.group(0)
        if val in _SAFE_NUMBERS:
            return val
        redactions.append(PIIRedaction(entity_type="ACCOUNT_NUMBER", preview=_mask_preview(val)))
        return "[ACCOUNT_REDACTED]"

    masked = _STANDALONE_LONG_DIGITS_RE.sub(_sub_long_digits, masked)

    return PIIMaskResult(
        masked_text=masked,
        redactions=redactions,
        contains_secret_credential=contains_secret,
    )
