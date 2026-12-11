"""Evaluate the fraud model and identify threshold/tier errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

try:
    from .train import TIER_NAMES, build_pipeline, load_data
except ImportError:
    from train import TIER_NAMES, build_pipeline, load_data


def evaluate(dataset: Path, report_dir: Path) -> dict:
    frame, labels = load_data(dataset)
    train_frame, test_frame, train_labels, test_labels = train_test_split(
        frame,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    pipeline = build_pipeline()
    pipeline.fit(train_frame, train_labels)
    probabilities = pipeline.predict_proba(test_frame)
    predictions = pipeline.predict(test_frame)

    matrix = confusion_matrix(test_labels, predictions, labels=[0, 1, 2])
    threshold_rows = []
    for label, name in TIER_NAMES.items():
        binary_true = (test_labels == label).astype(int)
        binary_score = probabilities[:, label]
        for threshold in np.arange(0.2, 0.91, 0.1):
            binary_pred = (binary_score >= threshold).astype(int)
            tp = int(np.sum((binary_true == 1) & (binary_pred == 1)))
            fp = int(np.sum((binary_true == 0) & (binary_pred == 1)))
            fn = int(np.sum((binary_true == 1) & (binary_pred == 0)))
            threshold_rows.append({
                "tier": name,
                "threshold": round(float(threshold), 2),
                "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                "false_positive_count": fp,
            })

    misclassified = []
    for i, (true, pred) in enumerate(zip(test_labels, predictions)):
        if true != pred:
            original = test_frame.iloc[i]
            misclassified.append({
                "text": str(original["text"]),
                "channel": str(original["channel"]),
                "actual_tier": TIER_NAMES[int(true)],
                "predicted_tier": TIER_NAMES[int(pred)],
                "risk_score": round(float(probabilities[i].max()), 6),
            })
    misclassified = sorted(
        misclassified, key=lambda row: row["risk_score"], reverse=True
    )[:20]

    report = {
        "test_size": int(len(test_frame)),
        "confusion_matrix": matrix.tolist(),
        "class_order": ["low", "medium", "high"],
        "threshold_tuning": threshold_rows,
        "top_misclassified": misclassified,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.savetxt(report_dir / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the fraud risk model")
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/sample_dataset.csv")
    )
    parser.add_argument(
        "--reports", type=Path, default=Path("reports")
    )
    args = parser.parse_args()
    report = evaluate(args.dataset, args.reports)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
