from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TfidfConfig:
    max_features: int = 8000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int | float = 1
    max_df: int | float = 1.0
    sublinear_tf: bool = True


@dataclass(frozen=True)
class LogisticRegressionConfig:
    C: float = 3.0
    class_weight: str | None = "balanced"
    max_iter: int = 1000


@dataclass(frozen=True)
class AppConfig:
    data_path: Path
    model_path: Path
    metrics_path: Path
    classification_report_path: Path
    confusion_matrix_path: Path
    test_size: float = 0.25
    random_state: int = 42
    tfidf: TfidfConfig = TfidfConfig()
    logistic_regression: LogisticRegressionConfig = LogisticRegressionConfig()


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    base_dir = config_path.parent.parent if config_path.parent.name == "config" else Path.cwd()
    return _parse_config(raw, base_dir=base_dir)


def _parse_config(raw: dict[str, Any], base_dir: Path) -> AppConfig:
    tfidf_raw = raw.get("tfidf", {})
    lr_raw = raw.get("logistic_regression", {})

    return AppConfig(
        data_path=_resolve_path(raw["data_path"], base_dir),
        model_path=_resolve_path(raw["model_path"], base_dir),
        metrics_path=_resolve_path(raw["metrics_path"], base_dir),
        classification_report_path=_resolve_path(raw["classification_report_path"], base_dir),
        confusion_matrix_path=_resolve_path(raw["confusion_matrix_path"], base_dir),
        test_size=float(raw.get("test_size", 0.25)),
        random_state=int(raw.get("random_state", 42)),
        tfidf=TfidfConfig(
            max_features=int(tfidf_raw.get("max_features", 8000)),
            ngram_range=tuple(tfidf_raw.get("ngram_range", [1, 2])),
            min_df=tfidf_raw.get("min_df", 1),
            max_df=tfidf_raw.get("max_df", 1.0),
            sublinear_tf=bool(tfidf_raw.get("sublinear_tf", True)),
        ),
        logistic_regression=LogisticRegressionConfig(
            C=float(lr_raw.get("C", 3.0)),
            class_weight=lr_raw.get("class_weight", "balanced"),
            max_iter=int(lr_raw.get("max_iter", 1000)),
        ),
    )


def _resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else base_dir / path
