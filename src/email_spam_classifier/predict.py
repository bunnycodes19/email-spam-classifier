from __future__ import annotations

from pathlib import Path

import joblib


def predict_message(model_path: str | Path, text: str) -> dict[str, float | str]:
    model = joblib.load(model_path)
    label_id = int(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    label = "spam" if label_id == 1 else "ham"
    confidence = float(probabilities[label_id])

    return {
        "label": label,
        "confidence": confidence,
        "ham_probability": float(probabilities[0]),
        "spam_probability": float(probabilities[1]),
    }
