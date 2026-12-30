"""FastAPI app. Model trains lazily on first use from the synthetic corpus."""
from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException

from . import __version__
from .credibility import DISCLAIMER, KNOWN_SOURCES, analyze
from .model import evaluate_held_out, get_default_model
from .schemas import (
    AnalyzeRequest, AnalyzeResponse, BatchAnalyzeRequest,
    BatchAnalyzeResponse, HealthResponse, MetricsResponse, SourceOut,
)

app = FastAPI(
    title="FakeNewsDetector",
    description="Fake news & viral forward risk checker for English and Roman Urdu. "
                "Not a fact-checker — see disclaimer in every response.",
    version=__version__,
)


def _to_response(text: str, source: str | None) -> AnalyzeResponse:
    try:
        result = analyze(text, source=source, model=get_default_model())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    data = asdict(result)
    return AnalyzeResponse(**data)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="FakeNewsDetector",
                          version=__version__, disclaimer=DISCLAIMER)


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_one(request: AnalyzeRequest) -> AnalyzeResponse:
    return _to_response(request.text, request.source)


@app.post("/analyze/batch", response_model=BatchAnalyzeResponse)
def analyze_batch(request: BatchAnalyzeRequest) -> BatchAnalyzeResponse:
    results = [_to_response(item.text, item.source) for item in request.items]
    return BatchAnalyzeResponse(results=results, count=len(results))


@app.get("/model/metrics", response_model=MetricsResponse)
def model_metrics() -> MetricsResponse:
    return MetricsResponse(**evaluate_held_out())


@app.get("/sources", response_model=list[SourceOut])
def sources() -> list[SourceOut]:
    return [SourceOut(**entry) for entry in KNOWN_SOURCES]
