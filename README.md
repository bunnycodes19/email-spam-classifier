# Email Spam Classifier

End-to-end NLP spam classification project built with Python, scikit-learn, TF-IDF, and Logistic Regression.

The project is structured as a reusable ML package rather than a one-off notebook. It supports data validation, preprocessing, model training, evaluation, prediction, artifact persistence, and automated tests.

## Project Highlights

- TF-IDF based text features with configurable n-grams and vocabulary size.
- Logistic Regression classifier with class balancing support.
- Reproducible train/test split and metrics reporting.
- CLI commands for training, evaluating, and predicting messages.
- Persisted model artifacts for later inference.
- Unit tests for data loading, preprocessing, model training, and prediction.

## Structure

```text
email_spam/
├── config/default.json              # Training and artifact settings
├── data/
│   ├── raw/.gitkeep                 # Put full datasets here
│   └── sample_messages.csv          # Tiny sample dataset for smoke tests
├── src/email_spam_classifier/
│   ├── cli.py                       # Command-line interface
│   ├── config.py                    # Config loading
│   ├── data.py                      # Dataset loading and validation
│   ├── pipeline.py                  # TF-IDF + Logistic Regression pipeline
│   ├── predict.py                   # Inference helpers
│   ├── text.py                      # Text normalization
│   └── train.py                     # Training and evaluation workflow
├── tests/                           # Automated tests
├── pyproject.toml
└── requirements.txt
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

## Dataset

The full SMS Spam Collection dataset is included in this repository at `data/raw/sms_spam_collection.csv`.

For a different SMS Spam Collection style dataset, place a CSV file in `data/raw/` and point the config to it.

Supported column formats:

- `label`, `message`
- `label`, `text`
- `v1`, `v2`
- `Category`, `Message`

Labels can be `spam` / `ham` or `1` / `0`.

The included `data/sample_messages.csv` is intentionally small and only meant to verify the pipeline quickly.

Recommended public datasets:

- UCI Machine Learning Repository: SMS Spam Collection, approximately 5.57K labelled SMS messages.
- Hugging Face mirror: `codesignal/sms-spam-collection`, CSV with `label,message`.
- Kaggle mirror: SMS Spam Collection datasets, usually CSV with either `label,message` or `v1,v2`.

To re-download the Hugging Face CSV directly:

```powershell
.\.venv\Scripts\spam-classifier download-data --output data/raw/sms_spam_collection.csv
```

To use a Kaggle or manually downloaded file, save it under `data/raw/` and update `config/full.json` if the filename differs.

## Train

```powershell
.\.venv\Scripts\spam-classifier train --config config/default.json
```

For the full downloaded dataset:

```powershell
    .\.venv\Scripts\spam-classifier train --config config/full.json
```

This writes:

- `artifacts/spam_classifier.joblib`
- `reports/metrics.json`
- `reports/classification_report.csv`
- `reports/confusion_matrix.csv`

## Evaluate

```powershell
.\.venv\Scripts\spam-classifier evaluate --config config/default.json
```

## Predict

```powershell
.\.venv\Scripts\spam-classifier predict --text "Congratulations, you won a free prize"
```

Or use a custom model artifact:

```powershell
.\.venv\Scripts\spam-classifier predict --model artifacts/spam_classifier.joblib --text "Can we meet tomorrow?"
```

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Resume-Ready Summary

Email Spam Classifier | Python, Scikit-learn, NLP, TF-IDF, Logistic Regression

- Built an end-to-end NLP classification system for labelled SMS/email messages with data validation, text preprocessing, TF-IDF feature extraction, Logistic Regression training, and saved inference artifacts.
- Implemented reproducible model evaluation with accuracy, precision, recall, F1-score, classification report, and confusion matrix outputs.
- Structured the project as a reusable Python package with CLI commands, configuration-driven training, automated tests, and production-style artifact management.
