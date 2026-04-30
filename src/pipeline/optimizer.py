"""Binary-search split-ratio optimizer for the training pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import LabelEncoder

from src.config import MODEL_NAMES, TEST_SIZE
from src.events.bus import PipelineEventBus
from src.models.schemas import (
    ModelMetrics,
    ProgressEvent,
    SplitCandidateRecord,
)
from src.pipeline.data import split_data
from src.pipeline.registry import get_model

logger = logging.getLogger(__name__)


@dataclass
class OptimizationCache:
    """Cached training state for the winning test_size split."""

    test_size: float
    X_train: Any
    X_test: Any
    y_train: pd.Series
    y_test: pd.Series
    trained_models: dict[str, Any]
    all_metrics: dict[str, ModelMetrics]
    vectorizer: Any = None


async def _eval_test_size(
    df: pd.DataFrame,
    test_size: float,
    label_encoder: LabelEncoder,
    bus: PipelineEventBus,
) -> tuple[OptimizationCache, SplitCandidateRecord]:
    """Split data at *test_size*, train all models, return cache + record."""
    X_train, X_test, y_train, y_test, vectorizer = split_data(
        df, test_size=test_size,
    )

    # Encode labels for XGBoost compatibility
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    # class_weights for weighted metrics
    class_weights = y_train.value_counts(normalize=True)

    all_metrics: dict[str, ModelMetrics] = {}
    trained_models: dict[str, Any] = {}

    for name in MODEL_NAMES:
        await bus.publish(
            ProgressEvent(
                stage="划分优化",
                model=name,
                status=f"test_size={test_size}, training...",
            ),
        )

        try:
            model = get_model(name)
            model.fit(X_train, y_train_enc)
            y_pred_enc = model.predict(X_test)
            y_pred = label_encoder.inverse_transform(y_pred_enc)

            metrics = ModelMetrics(
                accuracy=round(accuracy_score(y_test, y_pred), 4),
                macro_f1=round(
                    f1_score(y_test, y_pred, average="macro"), 4,
                ),
                weighted_f1=round(
                    f1_score(y_test, y_pred, average="weighted"), 4,
                ),
                weighted_accuracy=round(
                    _weighted_accuracy(y_test, y_pred, class_weights), 4,
                ),
                weighted_recall=round(
                    recall_score(y_test, y_pred, average="weighted"), 4,
                ),
                top3_accuracy=round(
                    _top_n_accuracy(model, X_test, y_test_enc, n=3), 4,
                ),
                top5_accuracy=round(
                    _top_n_accuracy(model, X_test, y_test_enc, n=5), 4,
                ),
            )
            all_metrics[name] = metrics
            trained_models[name] = model

            logger.info(
                "  test_size=%.2f %s: acc=%.4f macro_f1=%.4f",
                test_size, name, metrics.accuracy, metrics.macro_f1,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "  test_size=%.2f %s failed: %s", test_size, name, exc,
            )
            await bus.publish(
                ProgressEvent(
                    stage="划分优化",
                    model=name,
                    status=f"test_size={test_size}, failed: {exc}",
                ),
            )

    if not all_metrics:
        msg = f"All 5 models failed for test_size={test_size}"
        raise RuntimeError(msg)

    best_name, best_metrics = max(
        all_metrics.items(),
        key=lambda item: (item[1].macro_f1, item[1].accuracy),
    )

    cache = OptimizationCache(
        test_size=test_size,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        trained_models=trained_models,
        all_metrics=all_metrics,
        vectorizer=vectorizer,
    )

    record = SplitCandidateRecord(
        test_size=test_size,
        best_model=best_name,
        best_macro_f1=best_metrics.macro_f1,
        all_metrics=all_metrics,
    )

    return cache, record


async def run_split_optimization(
    df: pd.DataFrame,
    search_range: tuple[float, float],
    rounds: int,
    bus: PipelineEventBus,
) -> tuple[OptimizationCache, list[SplitCandidateRecord]]:
    """Binary-search for optimal test_size.

    Returns ``(winning_cache, trajectory)`` where *winning_cache* holds the
    split data + trained models + metrics for the optimal test_size.
    """
    lo, hi = search_range
    all_candidates: dict[float, tuple[OptimizationCache, SplitCandidateRecord]] = {}
    label_encoder = LabelEncoder()

    # Round 1: three evenly spaced points
    round1 = [lo, round((lo + hi) / 2, 4), hi]
    for size in round1:
        try:
            cache, record = await _eval_test_size(df, size, label_encoder, bus)
            all_candidates[size] = (cache, record)
        except RuntimeError:
            logger.warning("All models failed for test_size=%.2f, skipping", size)

    # Subsequent rounds: narrow around current best
    for r in range(2, rounds + 1):
        if not all_candidates:
            break
        best_record = max(
            (rec for _, rec in all_candidates.values()),
            key=lambda rec: rec.best_macro_f1,
        )
        quarter = (hi - lo) / (2 ** r)
        new_sizes = [
            round(best_record.test_size - quarter, 4),
            round(best_record.test_size + quarter, 4),
        ]
        # Clamp and deduplicate
        new_sizes = sorted({
            s for s in new_sizes
            if lo <= s <= hi and s not in all_candidates
        })

        if not new_sizes:
            continue

        for size in new_sizes:
            try:
                cache, record = await _eval_test_size(df, size, label_encoder, bus)
                all_candidates[size] = (cache, record)
            except RuntimeError:
                logger.warning("All models failed for test_size=%.2f, skipping", size)

    if not all_candidates:
        logger.warning(
            "All test_sizes failed, falling back to default test_size=%.2f",
            TEST_SIZE,
        )
        cache, record = await _eval_test_size(df, TEST_SIZE, label_encoder, bus)
        all_candidates[TEST_SIZE] = (cache, record)

    # Pick overall best
    overall_best = max(
        all_candidates.values(),
        key=lambda pair: pair[1].best_macro_f1,
    )

    trajectory = [rec for _, rec in all_candidates.values()]
    trajectory.sort(key=lambda r: r.test_size)

    return overall_best[0], trajectory


# ── Helpers ──────────────────────────────────────────────────────────────────


def _top_n_accuracy(model, X, y_true, n: int) -> float:
    """Top-N accuracy: fraction of samples where true label is in top N predictions."""
    try:
        scores = model.predict_proba(X)
    except (AttributeError, NotImplementedError):
        scores = model.decision_function(X)

    classes = model.classes_
    top_n_indices = np.argsort(scores, axis=1)[:, -n:]
    y_true_arr = y_true.values if hasattr(y_true, "values") else y_true
    matches = np.array([
        y_true_arr[i] in classes[top_n_indices[i]]
        for i in range(len(y_true_arr))
    ])
    return float(matches.mean())


def _weighted_accuracy(y_true, y_pred, class_weights: dict) -> float:
    """Weighted accuracy: class-weighted average of per-class accuracy."""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    weights = np.array([class_weights.get(cls, 0.0) for cls in np.unique(y_true)])
    weights = weights / weights.sum()
    return float(np.dot(per_class_acc, weights))
