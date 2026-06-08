from __future__ import annotations

from pathlib import Path

import pandas as pd

from email_spam_classifier.text import normalize_text


TEXT_COLUMN_CANDIDATES = ("message", "text", "v2", "Message", "sms")
LABEL_COLUMN_CANDIDATES = ("label", "target", "v1", "Category", "class")


def load_dataset(path: str | Path) -> pd.DataFrame:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    data = _read_dataset(dataset_path)
    label_column, text_column = _resolve_columns(data)

    cleaned = pd.DataFrame(
        {
            "text": data[text_column].map(normalize_text),
            "label": data[label_column].map(normalize_label),
        }
    )
    cleaned = cleaned.dropna().drop_duplicates().reset_index(drop=True)
    cleaned = cleaned[cleaned["text"].str.len() > 0].reset_index(drop=True)
    _validate_dataset(cleaned)
    return cleaned


def normalize_label(label: object) -> int:
    value = str(label).strip().lower()
    if value in {"spam", "1", "true", "yes"}:
        return 1
    if value in {"ham", "0", "false", "no", "not spam", "non-spam"}:
        return 0
    raise ValueError(f"Unsupported label value: {label!r}")


def _read_dataset(path: Path) -> pd.DataFrame:
    attempts = (
        {"sep": ",", "header": "infer"},
        {"sep": "\t", "header": None, "names": ["label", "message"]},
        {"sep": ",", "encoding": "latin-1", "header": "infer"},
    )

    last_error: Exception | None = None
    for options in attempts:
        try:
            data = pd.read_csv(path, encoding_errors="ignore", **options)
            if data.shape[1] >= 2:
                return data
        except Exception as error:  # pragma: no cover - useful for surfacing all parse failures.
            last_error = error

    if last_error:
        raise ValueError(f"Could not parse dataset {path}: {last_error}") from last_error
    raise ValueError(f"Could not parse dataset {path}: expected at least two columns.")


def _resolve_columns(data: pd.DataFrame) -> tuple[str, str]:
    label_column = _find_column(data, LABEL_COLUMN_CANDIDATES)
    text_column = _find_column(data, TEXT_COLUMN_CANDIDATES)
    return label_column, text_column


def _find_column(data: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in data.columns:
            return candidate
    raise ValueError(
        f"Could not find any of {candidates} in dataset columns: {list(data.columns)}"
    )


def _validate_dataset(data: pd.DataFrame) -> None:
    if data.empty:
        raise ValueError("Dataset is empty after cleaning.")

    labels = set(data["label"].unique())
    if labels != {0, 1}:
        raise ValueError(f"Dataset must contain both ham and spam labels. Found: {labels}")
