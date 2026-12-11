# USSD Fraud Guard AI

A reproducible, CPU-friendly model for scoring mobile-money, SMS, and USSD social-engineering fraud attempts. It returns `low`, `medium`, or `high` risk tiers plus explainable text/context indicators.

## Repository layout

```text
data/sample_dataset.csv
src/features.py
src/train.py
src/evaluate.py
src/predict.py
tests/
models/       # generated
reports/      # generated
```

The synthetic dataset contains no real phone numbers, account numbers, personal names, or PII. The model uses TF-IDF text features and small numerical/context features for amount, hour, and new-recipient status. Logistic Regression keeps training and inference practical on low-resource CPUs.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train

```bash
python src/train.py \
  --dataset data/sample_dataset.csv \
  --model models/fraud_model.joblib \
  --report reports/training_metrics.json
```

Training uses stratified cross-validation, balanced class weights, macro precision/recall/F1, macro ROC-AUC, false-positive counts, and confusion-matrix metrics. The random seed is fixed at `42`.

## Evaluate

```bash
python src/evaluate.py \
  --dataset data/sample_dataset.csv \
  --reports reports
```

This writes `reports/evaluation.json` and `reports/confusion_matrix.csv`, including tier threshold rows and top misclassified examples.

## Inference

```bash
python src/predict.py \
  "Bank security: pay 500 now and share your OTP" \
  --channel sms \
  --amount 500 \
  --hour 1 \
  --new-recipient
```

Python API:

```python
from src.predict import predict_fraud

result = predict_fraud(
    "Your account is suspended. Dial *999# now.",
    channel="ussd",
    amount=100,
    hour=2,
    is_new_recipient=True,
)
print(result)
```

The result contains `risk_score`, `tier`, per-tier probabilities, and `top_reasons`.

## Tests

```bash
pytest -q
```

## Risk tiers

- **Low:** no strong fraud patterns.
- **Medium:** a suspicious combination or a plausible-lure indicator.
- **High:** urgent action combined with payment redirection, credential theft, authority spoofing, or anomalous context.

Scores are probabilistic estimates, not guarantees. Thresholds and language patterns must be validated on authorized, representative data before production use.

## Limitations

- The sample dataset is small and synthetic; it does not represent every locale or language.
- Detecting fraud is adversarial. Attackers will adapt, so monitoring and retraining are required.
- Regex and TF-IDF signals can miss obfuscated or multilingual phrases.
- The model does not replace reporting channels, fraud operations, or human review.

## Privacy and ethics

- Do not upload sensitive fraud reports or PII to this project.
- Minimize fields, redact identifiers, set short retention periods, and encrypt data at rest/in transit.
- Obtain appropriate authorization before collecting or processing real messages or transactions.
- Show explainable reasons and allow human appeal where decisions affect users.
- Continuously test false positives and ensure access controls and audit logging.
