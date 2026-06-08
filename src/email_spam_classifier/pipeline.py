from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from email_spam_classifier.config import AppConfig
from email_spam_classifier.text import normalize_text


def build_pipeline(config: AppConfig) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    max_features=config.tfidf.max_features,
                    ngram_range=config.tfidf.ngram_range,
                    min_df=config.tfidf.min_df,
                    max_df=config.tfidf.max_df,
                    sublinear_tf=config.tfidf.sublinear_tf,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=config.logistic_regression.C,
                    class_weight=config.logistic_regression.class_weight,
                    max_iter=config.logistic_regression.max_iter,
                    random_state=config.random_state,
                ),
            ),
        ]
    )
