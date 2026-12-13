"""Train and evaluate a text classifier on the UCI SMS Spam Collection."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
from urllib.request import urlopen
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / ".artifacts" / "sms-spam.joblib"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
LABELS = ("ham", "spam")
SEED = 42


def normalize(message: str) -> str:
    text = unicodedata.normalize("NFKC", message).casefold()
    text = re.sub(r"(?:https?://|www\.)\S+", " urltoken ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " emailtoken ", text)
    text = re.sub(r"\d+(?:[ -]\d+)*", " numbertoken ", text)
    return " ".join(text.split())


def load_corpus(payload: bytes) -> tuple[list[str], list[str], dict[str, int]]:
    grouped: dict[str, set[str]] = {}
    total = 0
    for number, line in enumerate(payload.decode("utf-8-sig").split("\n"), start=1):
        if not line.strip():
            continue
        label, separator, message = line.partition("\t")
        text = normalize(message)
        if not separator or label not in LABELS or not text:
            raise ValueError(f"Expected a tab-separated ham/spam record on line {number}.")
        grouped.setdefault(text, set()).add(label)
        total += 1

    unambiguous = [(text, next(iter(labels))) for text, labels in grouped.items() if len(labels) == 1]
    messages = [text for text, _ in unambiguous]
    targets = [label for _, label in unambiguous]
    if len(set(targets)) != len(LABELS):
        raise ValueError("The corpus must contain both ham and spam after deduplication.")
    return messages, targets, {
        "raw_rows": total,
        "repeated_normalized_rows": total - len(grouped),
        "conflicting_normalized_messages": len(grouped) - len(messages),
        "usable_rows": len(messages),
    }


def select_threshold(labels: list[str], scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores, pos_label="spam")
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]).clip(min=1e-12)
    best = max(range(len(thresholds)), key=lambda i: (f1[i], precision[i], thresholds[i]))
    return float(thresholds[best])


def evaluate(labels: list[str], predictions: list[str] | np.ndarray, scores: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label="spam", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=LABELS).ravel()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "average_precision": float(average_precision_score(np.asarray(labels) == "spam", scores)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def fit_and_evaluate(payload: bytes) -> dict:
    messages, labels, counts = load_corpus(payload)
    development, test, y_development, y_test = train_test_split(
        messages, labels, test_size=0.20, stratify=labels, random_state=SEED
    )
    training, validation, y_train, y_validation = train_test_split(
        development, y_development, test_size=0.25, stratify=y_development, random_state=SEED
    )

    baseline = DummyClassifier(strategy="most_frequent").fit(training, y_train)
    baseline_column = list(baseline.classes_).index("spam")
    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
    ).fit(training, y_train)
    spam_column = list(pipeline.classes_).index("spam")
    threshold = select_threshold(y_validation, pipeline.predict_proba(validation)[:, spam_column])
    scores = pipeline.predict_proba(test)[:, spam_column]
    report = {
        "dataset": {
            "name": "UCI SMS Spam Collection",
            "doi": "10.24432/C5CC84",
            "sha256": hashlib.sha256(payload).hexdigest(),
            **counts,
        },
        "seed": SEED,
        "splits": {
            name: dict(Counter(split))
            for name, split in (("train", y_train), ("validation", y_validation), ("test", y_test))
        },
        "baseline": {
            "name": "Most frequent class",
            "test": evaluate(y_test, baseline.predict(test), baseline.predict_proba(test)[:, baseline_column]),
        },
        "model": {
            "name": "TF-IDF + logistic regression",
            "threshold": threshold,
            "test": evaluate(y_test, np.where(scores >= threshold, "spam", "ham"), scores),
        },
    }
    return {"pipeline": pipeline, "spam_column": spam_column, "report": report}


def download_corpus() -> bytes:
    with urlopen(DATA_URL, timeout=45) as response:
        data = response.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("Unexpected UCI archive size.")
    with ZipFile(BytesIO(data)) as archive:
        entry = archive.getinfo("SMSSpamCollection")
        if entry.file_size > 1_000_000:
            raise ValueError("Unexpected corpus size.")
        return archive.read(entry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Use an extracted UCI SMSSpamCollection file instead of downloading it.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Output path for the trusted local model artifact.")
    parser.add_argument("--report", type=Path, default=ROOT / "metrics.json", help="Output path for aggregate metrics.")
    args = parser.parse_args()

    payload = args.data.read_bytes() if args.data else download_corpus()
    bundle = fit_and_evaluate(payload)
    report = bundle["report"]
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.model.parent) as staging:
        temporary_model = Path(staging) / "model.joblib"
        joblib.dump(bundle, temporary_model, compress=3)
        temporary_model.replace(args.model)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Test spam F1: {report['model']['test']['f1']:.4f}")
    print("Saved the trained model and aggregate metrics.")


if __name__ == "__main__":
    main()
