"""Serve the SMS classifier and its local demo with FastAPI."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints

from train import MODEL_PATH, ROOT, normalize


class Message(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Prediction(BaseModel):
    label: Literal["ham", "spam"]
    spam_score: float
    threshold: float


def get_bundle(request: Request) -> dict:
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model unavailable. Run python train.py, then restart the app.")
    return bundle


def create_app(model_path: Path = MODEL_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.bundle = joblib.load(model_path) if model_path.is_file() else None
        yield

    application = FastAPI(title="SMS Spam Classifier", version="0.1.0", lifespan=lifespan)

    @application.get("/", response_class=FileResponse, include_in_schema=False)
    def demo() -> FileResponse:
        return FileResponse(ROOT / "demo.html", media_type="text/html")

    @application.get("/health")
    def health(request: Request) -> dict[str, str]:
        get_bundle(request)
        return {"status": "ready"}

    @application.get("/metrics")
    def metrics(request: Request) -> dict:
        return get_bundle(request)["report"]

    @application.post("/predict")
    def predict(message: Message, request: Request) -> Prediction:
        bundle = get_bundle(request)
        score = float(bundle["pipeline"].predict_proba([normalize(message.text)])[0, bundle["spam_column"]])
        threshold = bundle["report"]["model"]["threshold"]
        return Prediction(label="spam" if score >= threshold else "ham", spam_score=score, threshold=threshold)

    return application


app = create_app()
