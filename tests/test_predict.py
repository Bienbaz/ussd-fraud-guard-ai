from src.predict import predict_fraud
from src.train import train
from pathlib import Path


def test_inference_schema():
    model_path = Path("/tmp/ussd-fraud-test-model.joblib")
    train(
        Path("data/sample_dataset.csv"),
        model_path,
        Path("/tmp/ussd-fraud-test-metrics.json"),
    )
    result = predict_fraud(
        "Bank security: send a fee and share OTP now",
        channel="sms",
        amount=500,
        hour=1,
        is_new_recipient=True,
        model_path=model_path,
    )
    assert set(result) == {"risk_score", "tier", "probabilities", "top_reasons"}
    assert result["tier"] in {"low", "medium", "high"}
    assert 0.0 <= result["risk_score"] <= 1.0
    assert set(result["probabilities"]) == {"low", "medium", "high"}
