"""Text and metadata feature engineering for fraud risk scoring."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np


SIGNAL_PATTERNS: dict[str, tuple[str, str]] = {
    "authority_spoofing": (
        "Authority spoofing",
        r"\b(bank|agent|mobile money|telecom|support|admin|police|ombudsman|fraud team)\b",
    ),
    "urgency": (
        "Urgency pressure",
        r"\b(immediate|urgent|now|today|minutes?|expire(d|s)?|suspend(ed)?|locked|act fast|final notice)\b",
    ),
    "payment_redirection": (
        "Payment redirection",
        r"\b(pay|payment|send|transfer|deposit|fee|pin|cash out|refund|reversal)\b",
    ),
    "credential_request": (
        "Credential or PIN request",
        r"\b(pin|password|otp|one.?time|verification code|secret code|credentials?)\b",
    ),
    "account_takeover": (
        "Account takeover or SIM-swap prompt",
        r"\b(sim.?swap|account takeover|blocked account|activate|reactivate|link your|verify your account)\b",
    ),
    "malicious_callback": (
        "Malicious callback or dial instruction",
        r"\b(call back|callback|dial|ussd|short code)\b|\*[\d#*]+#?",
    ),
    "unusual_amount": (
        "Unusual amount",
        r".",
    ),
    "anomalous_timing": (
        "Anomalous timing",
        r".",
    ),
}

NUMERIC_COLUMNS = ["amount", "hour", "is_new_recipient"]


def normalize_text(text: str) -> str:
    """Normalize text without retaining or guessing personal identifiers."""
    text = (text or "").lower()
    text = re.sub(r"https?://\S+", " link ", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"[^a-z0-9*#.,!?%+\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_reasons(
    text: str,
    amount: float | None = None,
    hour: int | None = None,
    is_new_recipient: bool | int | None = None,
) -> list[str]:
    """Return short human-readable signals present in a message/context."""
    normalized = normalize_text(text)
    reasons: list[str] = []

    for key, (label, pattern) in SIGNAL_PATTERNS.items():
        if key == "unusual_amount":
            if amount is not None and amount >= 1000:
                reasons.append(label)
        elif key == "anomalous_timing":
            if hour is not None and (hour <= 5 or hour >= 23):
                reasons.append(label)
        elif key == "malicious_callback":
            if re.search(pattern, normalized):
                reasons.append(label)
        elif re.search(pattern, normalized):
            reasons.append(label)

    if is_new_recipient in (True, 1, "1"):
        reasons.append("New recipient")

    return reasons


def reason_features(
    texts: Iterable[str],
    amounts: Iterable[float],
    hours: Iterable[int],
    new_recipients: Iterable[bool | int],
) -> np.ndarray:
    """Produce a small fixed-width matrix of interpretable signal features."""
    keys = list(SIGNAL_PATTERNS)
    matrix = np.zeros((len(list(texts := list(texts))), len(keys) + 1), dtype=np.float32)
    amounts = list(amounts)
    hours = list(hours)
    new_recipients = list(new_recipients)

    for i, text in enumerate(texts):
        reasons = extract_reasons(
            text,
            amounts[i] if i < len(amounts) else None,
            hours[i] if i < len(hours) else None,
            new_recipients[i] if i < len(new_recipients) else None,
        )
        reason_labels = set(reasons)
        for j, key in enumerate(keys):
            matrix[i, j] = 1.0 if SIGNAL_PATTERNS[key][0] in reason_labels else 0.0
        matrix[i, -1] = (
            float(new_recipients[i]) if i < len(new_recipients) else 0.0
        )
    return matrix
