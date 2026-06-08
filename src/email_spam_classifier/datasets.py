from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve


DEFAULT_DATASET_URL = (
    "https://huggingface.co/datasets/codesignal/sms-spam-collection/"
    "resolve/main/sms-spam-collection.csv"
)


def download_dataset(output_path: str | Path, url: str = DEFAULT_DATASET_URL) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, destination)
    return destination
