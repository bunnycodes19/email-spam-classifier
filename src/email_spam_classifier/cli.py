from __future__ import annotations

import argparse
import json
from pathlib import Path

from email_spam_classifier.config import load_config
from email_spam_classifier.datasets import DEFAULT_DATASET_URL, download_dataset
from email_spam_classifier.predict import predict_message
from email_spam_classifier.train import evaluate_model, train_model


DEFAULT_CONFIG_PATH = Path("config/default.json")
DEFAULT_MODEL_PATH = Path("artifacts/spam_classifier.joblib")
DEFAULT_DATASET_PATH = Path("data/raw/sms_spam_collection.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate, and run an email spam classifier.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the spam classifier.")
    train_parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, type=Path)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a saved classifier.")
    evaluate_parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, type=Path)

    predict_parser = subparsers.add_parser("predict", help="Predict whether one message is spam.")
    predict_parser.add_argument("--model", default=DEFAULT_MODEL_PATH, type=Path)
    predict_parser.add_argument("--text", required=True)

    download_parser = subparsers.add_parser("download-data", help="Download a public SMS spam dataset.")
    download_parser.add_argument("--url", default=DEFAULT_DATASET_URL)
    download_parser.add_argument("--output", default=DEFAULT_DATASET_PATH, type=Path)

    args = parser.parse_args()

    if args.command == "train":
        config = load_config(args.config)
        print(json.dumps(train_model(config), indent=2))
    elif args.command == "evaluate":
        config = load_config(args.config)
        print(json.dumps(evaluate_model(config), indent=2))
    elif args.command == "predict":
        print(json.dumps(predict_message(args.model, args.text), indent=2))
    elif args.command == "download-data":
        path = download_dataset(args.output, args.url)
        print(json.dumps({"downloaded_to": str(path)}, indent=2))


if __name__ == "__main__":
    main()
