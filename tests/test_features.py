from src.features import extract_reasons, normalize_text


def test_normalize_text():
    assert normalize_text("  URGENT\nAccount   Locked  ") == "urgent account locked"


def test_extract_reasons_for_high_risk_prompt():
    reasons = extract_reasons(
        "Dial *999# and share your OTP now; urgent fee transfer",
        amount=1500,
        hour=1,
        is_new_recipient=True,
    )
    assert "Urgency pressure" in reasons
    assert "Credential or PIN request" in reasons
    assert "Malicious callback or dial instruction" in reasons
    assert "Anomalous timing" in reasons
