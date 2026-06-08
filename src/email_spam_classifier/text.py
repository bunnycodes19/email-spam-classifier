from __future__ import annotations

import re
import string


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.-]+@[\w.-]+\.\w+\b")
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
MULTISPACE_PATTERN = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    """Normalize noisy message text before vectorization."""
    value = "" if text is None else str(text)
    value = value.lower()
    value = URL_PATTERN.sub(" urltoken ", value)
    value = EMAIL_PATTERN.sub(" emailtoken ", value)
    value = PHONE_PATTERN.sub(" phonetoken ", value)
    value = value.translate(str.maketrans("", "", string.punctuation))
    value = MULTISPACE_PATTERN.sub(" ", value)
    return value.strip()
