"""CPU-friendly inference CLI and Python API for fraud risk scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

try:
    from .features import extract_reasons, normalize_text
except ImportError:
    from features import extract_reasons, normalize_text

DEFAULT_MODEL = Path("models/fraud_model.joblib")


def predict_fraud(
    text: str,
    *,
    channel: str = "sms",
    amount: float | None = None,
    hour: int | None = None,
    is_new_recipient: bool | int = False,
    model_path: str | Path = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Return a risk score, tier, and explainable indicators."""
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    row = pd.DataFrame([{
        "text": normalize_text(text),
        "channel": str(channel).strip().lower(),
        "amount": float(amount) if amount is not None else 0.0,
        "hour": int(hour) if hour is not None else 12,
        "is_new_recipient": int(bool(is_new_recipient)),
    }])
    probabilities = pipeline.predict_proba(row)[0]
    label = int(probabilities.argmax())
    tier_names = artifact["tier_names"]
    tier = tier_names[label]

    reasons = extract_reasons(
        text,
        amount=amount,
        hour=hour,
        is_new_recipient=is_new_recipient,
    )

    if not reasons:
        reasons = ["No strong fraud indicators detected"]

    return {
        "risk_score": round(float(probabilities[label]), 6),
        "tier": tier,
        "probabilities": {
            tier_names[i]: round(float(probabilities[i]), 6)
            for i in range(len(probabilities))
        },
        "top_reasons": reasons[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a fraud attempt")
    parser.add_argument("text", help="Message or USSD instruction text")
    parser.add_argument("--channel", default="sms", choices=["sms", "ussd", "mobile_money"])
    parser.add_argument("--amount", type=float)
    parser.add_argument("--hour", type=int)
    parser.add_argument("--new-recipient", action="store_true")
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL
    )
    args = parser.parse_args()
    print(json.dumps(predict_fraud(
        args.text,
        channel=args.channel,
        amount=args.amount,
        hour=args.hour,
        is_new_recipient=args.new_recipient,
        model_path=args.model,
    ), indent=2))


if __name__ == "__main__":
    main()
