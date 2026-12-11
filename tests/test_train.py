from pathlib import Path

from src.train import load_data, train


def test_dataset_loads():
    frame, labels = load_data(Path("data/sample_dataset.csv"))
    assert len(frame) == len(labels)
    assert set(labels.tolist()) == {0, 1, 2}


def test_training_produces_artifacts(tmp_path):
    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "metrics.json"
    report = train(
        Path("data/sample_dataset.csv"),
        model_path,
        report_path,
    )
    assert model_path.exists()
    assert report_path.exists()
    assert {"low", "medium", "high"} == set(report["per_tier"])
