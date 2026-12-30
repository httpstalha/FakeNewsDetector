"""Pydantic request/response models for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Headline, article text or WhatsApp forward")
    source: str | None = Field(default=None, description="Optional source name or domain")


class BatchAnalyzeRequest(BaseModel):
    items: list[AnalyzeRequest] = Field(..., min_length=1, max_length=100)


class SignalOut(BaseModel):
    name: str
    score: float
    detail: str


class TokenOut(BaseModel):
    token: str
    contribution: float


class AnalyzeResponse(BaseModel):
    verdict: str
    confidence: float
    fake_probability: float
    model_probability: float
    signal_score: float
    language: str
    reasons: list[str]
    signals: list[SignalOut]
    top_tokens: list[TokenOut]
    summary_roman_urdu: str
    checklist: list[str]
    share_advice: str
    disclaimer: str


class BatchAnalyzeResponse(BaseModel):
    results: list[AnalyzeResponse]
    count: int


class MetricsResponse(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: dict[str, int]
    support: int
    train_size: int
    test_size: int
    vocabulary_size: int


class SourceOut(BaseModel):
    name: str
    type: str
    tier: str
    domain: str


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    disclaimer: str
