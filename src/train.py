"""Train a lightweight, reproducible fraud-risk classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .features import NUMERIC_COLUMNS, normalize_text
except ImportError:
    from features import NUMERIC_COLUMNS, normalize_text

RANDOM_SEED = 42
TIER_NAMES = {0: "low", 1: "medium", 2: "high"}


def build_pipeline() -> Pipeline:
    """Build TF-IDF + numeric metadata logistic-regression pipeline."""
    text_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(
                preprocessor=normalize_text,
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                max_features=5000,
                strip_accents="unicode",
            ))
        ]
    )
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("text", text_pipeline, "text"),
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
        ]
    )
    classifier = LogisticRegression(
        class_weight="balanced",
        C=2.0,
        max_iter=500,
        random_state=RANDOM_SEED,
        solver="lbfgs",
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def load_data(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_csv(path)
    required = {"text", "channel", "amount", "hour", "is_new_recipient", "risk_tier"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    frame["text"] = frame["text"].fillna("").map(str)
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    frame["hour"] = pd.to_numeric(frame["hour"], errors="coerce")
    frame["is_new_recipient"] = pd.to_numeric(
        frame["is_new_recipient"], errors="coerce"
    ).fillna(0)

    tier_to_label = {name: label for label, name in TIER_NAMES.items()}
    unknown = set(frame["risk_tier"].str.lower()) - set(tier_to_label)
    if unknown:
        raise ValueError(f"Unknown risk tiers: {sorted(unknown)}")
    labels = frame["risk_tier"].str.lower().map(tier_to_label).to_numpy()
    if len(set(labels)) < 2:
        raise ValueError("Training requires at least two risk tiers")
    return frame, labels


def train(dataset: Path, model_output: Path, report_output: Path) -> dict:
    frame, labels = load_data(dataset)
    pipeline = build_pipeline()

    counts = np.bincount(labels, minlength=3)
    cv_splits = min(5, int(counts[counts > 0].min()))
    if cv_splits < 2:
        raise ValueError("Each risk tier needs at least 2 examples for cross-validation")

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_SEED)
    predictions = cross_val_predict(
        pipeline, frame, labels, cv=cv, method="predict", n_jobs=1
    )
    probabilities = cross_val_predict(
        pipeline, frame, labels, cv=cv, method="predict_proba", n_jobs=1
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2], zero_division=0
    )
    per_tier = {}
    for label, name in TIER_NAMES.items():
        fp = int(
            np.sum((predictions == label) & (labels != label))
        )
        per_tier[name] = {
            "precision": float(precision[label]),
            "recall": float(recall[label]),
            "f1": float(f1[label]),
            "support": int(support[label]),
            "false_positive_count": fp,
        }

    roc_auc = float(
        roc_auc_score(
            labels,
            probabilities,
            multi_class="ovr",
            average="macro",
        )
    )
    report = {
        "cv_folds": cv_splits,
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": roc_auc,
        "per_tier": per_tier,
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1, 2]
        ).tolist(),
        "class_order": ["low", "medium", "high"],
        "random_seed": RANDOM_SEED,
    }

    pipeline.fit(frame, labels)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "tier_names": TIER_NAMES,
            "numeric_columns": NUMERIC_COLUMNS,
            "random_seed": RANDOM_SEED,
        },
        model_output,
    )
    report_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud risk model")
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/sample_dataset.csv")
    )
    parser.add_argument(
        "--model", type=Path, default=Path("models/fraud_model.joblib")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("reports/training_metrics.json")
    )
    args = parser.parse_args()
    report = train(args.dataset, args.model, args.report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
