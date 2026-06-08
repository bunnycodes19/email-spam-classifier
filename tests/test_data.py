from __future__ import annotations

from email_spam_classifier.data import load_dataset, normalize_label


def test_load_dataset_normalizes_supported_columns() -> None:
    data = load_dataset("data/sample_messages.csv")

    assert list(data.columns) == ["text", "label"]
    assert set(data["label"]) == {0, 1}
    assert data["text"].str.islower().all()


def test_normalize_label_supports_common_values() -> None:
    assert normalize_label("spam") == 1
    assert normalize_label("ham") == 0
    assert normalize_label("1") == 1
    assert normalize_label("0") == 0


def test_load_dataset_supports_headerless_tsv(tmp_path) -> None:
    dataset = tmp_path / "SMSSpamCollection"
    dataset.write_text(
        "ham\tCan we meet today?\n"
        "spam\tWIN cash now by texting CLAIM\n",
        encoding="utf-8",
    )

    data = load_dataset(dataset)

    assert data.shape == (2, 2)
    assert set(data["label"]) == {0, 1}
