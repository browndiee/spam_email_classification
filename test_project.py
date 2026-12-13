import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from app import create_app
from train import load_corpus, normalize, select_threshold


def test_same_normalized_text_cannot_appear_in_both_splits():
    records = b"ham\tMeet at noon\nham\t Meet  at NOON\nspam\tFree prize\nham\tCall 123\nspam\tCall 456\n"
    messages, labels, counts = load_corpus(records)
    assert messages == ["meet at noon", "free prize"]
    assert labels == ["ham", "spam"]
    assert counts == {
        "raw_rows": 5,
        "repeated_normalized_rows": 2,
        "conflicting_normalized_messages": 1,
        "usable_rows": 2,
    }


def test_normalization_masks_contact_tokens_and_numbers():
    text = " Contact test@example.org, see https://example.org or call 123 456. "
    assert normalize(text) == "contact emailtoken , see urltoken or call numbertoken ."


def test_threshold_uses_best_f1():
    assert select_threshold(["ham", "spam", "ham", "spam"], np.array([.1, .3, .2, .7])) == .3


def test_api_predicts_and_validates_input(tmp_path):
    pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(
        ["meet at library", "see you for lunch", "free prize reward", "claim free reward"],
        ["ham", "ham", "spam", "spam"],
    )
    model_path = tmp_path / "test.joblib"
    report = {"model": {"threshold": .5}}
    joblib.dump({"pipeline": pipeline, "report": report, "spam_column": list(pipeline.classes_).index("spam")}, model_path)
    with TestClient(create_app(model_path)) as client:
        assert client.get("/health").json() == {"status": "ready"}
        assert client.get("/metrics").json() == report
        assert client.get("/").status_code == 200
        assert client.post("/predict", json={"text": "CLAIM FREE PRIZE"}).json()["label"] == "spam"
        assert client.post("/predict", json={"text": "Meet at the library"}).json()["label"] == "ham"
        for invalid in ({}, {"text": "  "}, {"text": "x" * 2001}):
            assert client.post("/predict", json=invalid).status_code == 422


def test_missing_model_reports_not_ready(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json={"text": "Sample"}).status_code == 503
