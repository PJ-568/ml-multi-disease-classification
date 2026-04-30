"""Pydantic schema definitions for the ML pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Union

from pydantic import BaseModel, Field


# ── Status ──────────────────────────────────────────────────────────────────
class PipelineStatus(str, Enum):
    idle = "idle"
    running = "running"
    done = "done"
    error = "error"


# ── Metrics ─────────────────────────────────────────────────────────────────
class ModelMetrics(BaseModel):
    """Per-model evaluation metrics."""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    weighted_accuracy: float
    weighted_recall: float
    top3_accuracy: float
    top5_accuracy: float


class PerDiseaseBestRecord(BaseModel):
    """Single disease → best-performing model."""

    disease_name: str
    best_model: str
    f1_score: float
    precision: float
    recall: float


class StageRecord(BaseModel):
    """Record for each pipeline stage."""

    stage_name: str
    details: dict = Field(default_factory=dict)

    # Only populated for model-training / validation stages
    model_metrics: dict[str, ModelMetrics] = Field(default_factory=dict)
    best_model: str | None = None

    # Validation-stage extras
    classification_report: str | None = None
    confusion_matrix: list[list[int]] | None = None


class SplitCandidateRecord(BaseModel):
    """单个候选比例的全部评估结果"""

    test_size: float
    best_model: str
    best_macro_f1: float
    all_metrics: dict[str, ModelMetrics]


class DatasetAnalysis(BaseModel):
    """Cached dataset analysis result."""

    total_samples: int
    num_classes: int
    class_distribution: dict[str, int]
    top_symptoms: list[tuple[str, int]]


# ── Events ──────────────────────────────────────────────────────────────────
class StageEvent(BaseModel):
    type: Literal["stage"] = "stage"
    stage_name: str
    data: StageRecord


class ProgressEvent(BaseModel):
    type: Literal["progress"] = "progress"
    stage: str
    model: str | None = None
    status: str


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str
    stage: str | None = None
    model: str | None = None
    details: str | None = None


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    best_model: str
    metrics: dict


PipelineEvent = Union[StageEvent, ProgressEvent, ErrorEvent, DoneEvent]
