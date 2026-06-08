from __future__ import annotations

from email_spam_classifier.text import normalize_text


def test_normalize_text_replaces_common_noise() -> None:
    text = normalize_text("WIN now!!! Visit https://example.com or call +1 555 123 4567")

    assert "urltoken" in text
    assert "phonetoken" in text
    assert "!!!" not in text
    assert text == text.lower()
