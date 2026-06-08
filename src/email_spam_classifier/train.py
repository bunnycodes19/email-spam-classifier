from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from email_spam_classifier.config import AppConfig
from email_spam_classifier.data import load_dataset
from email_spam_classifier.pipeline import build_pipeline


def train_model(config: AppConfig) -> dict[str, Any]:
    data = load_dataset(config.data_path)

    x_train, x_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=data["label"],
    )

    model = build_pipeline(config)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    metrics = calculate_metrics(y_test, predictions)

    _save_model(model, config.model_path)
    _save_metrics(metrics, config.metrics_path)
    _save_classification_report(y_test, predictions, config.classification_report_path)
    _save_confusion_matrix(y_test, predictions, config.confusion_matrix_path)

    return metrics


def evaluate_model(config: AppConfig) -> dict[str, Any]:
    data = load_dataset(config.data_path)
    model = joblib.load(config.model_path)

    _, x_test, _, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=data["label"],
    )

    predictions = model.predict(x_test)
    metrics = calculate_metrics(y_test, predictions)

    _save_metrics(metrics, config.metrics_path)
    _save_classification_report(y_test, predictions, config.classification_report_path)
    _save_confusion_matrix(y_test, predictions, config.confusion_matrix_path)
    return metrics


def calculate_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, Any]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def _save_model(model: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def _save_metrics(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable_metrics = {key: round(float(value), 6) for key, value in metrics.items()}
    path.write_text(json.dumps(serializable_metrics, indent=2), encoding="utf-8")


def _save_classification_report(y_true: pd.Series, y_pred: pd.Series, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        y_true,
        y_pred,
        target_names=["ham", "spam"],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(path)


def _save_confusion_matrix(y_true: pd.Series, y_pred: pd.Series, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    pd.DataFrame(matrix, index=["actual_ham", "actual_spam"], columns=["pred_ham", "pred_spam"]).to_csv(path)
