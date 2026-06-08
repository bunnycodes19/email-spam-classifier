from __future__ import annotations

from dataclasses import replace

from email_spam_classifier.config import load_config
from email_spam_classifier.predict import predict_message
from email_spam_classifier.train import train_model


def test_train_model_writes_artifacts(tmp_path) -> None:
    config = load_config("config/default.json")
    config = replace(
        config,
        model_path=tmp_path / "model.joblib",
        metrics_path=tmp_path / "metrics.json",
        classification_report_path=tmp_path / "classification_report.csv",
        confusion_matrix_path=tmp_path / "confusion_matrix.csv",
    )

    metrics = train_model(config)
    prediction = predict_message(config.model_path, "Free prize winner claim now")

    assert config.model_path.exists()
    assert config.metrics_path.exists()
    assert config.classification_report_path.exists()
    assert config.confusion_matrix_path.exists()
    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
    assert prediction["label"] in {"ham", "spam"}
