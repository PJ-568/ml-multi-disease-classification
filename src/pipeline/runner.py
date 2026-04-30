"""Pipeline runner: serial training + evaluation + comparison."""

from __future__ import annotations

import logging
from typing import Any

from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder

from src.config import SPLIT_OPTIMIZE_RANGE, SPLIT_OPTIMIZE_ROUNDS
from src.events.bus import PipelineEventBus
from src.models.schemas import (
    DoneEvent,
    ErrorEvent,
    ModelMetrics,
    PerDiseaseBestRecord,
    PipelineStatus,
    StageEvent,
    StageRecord,
)
from src.pipeline.data import prepare_data
from src.pipeline.optimizer import run_split_optimization
from src.storage.artifacts import save_best_model, save_label_encoder, save_model, save_vectorizer

logger = logging.getLogger(__name__)


def _analyze_per_disease_best(
    trained_models: dict[str, Any],
    X_test,
    y_test,
    label_encoder,
) -> list[PerDiseaseBestRecord]:
    """For each disease class, find which model predicts it best."""
    y_encoded = label_encoder.transform(y_test)
    class_names = label_encoder.classes_

    # Precompute predictions once per model
    predictions: dict[str, Any] = {
        name: model.predict(X_test)
        for name, model in trained_models.items()
    }

    results: list[PerDiseaseBestRecord] = []

    for i, disease_name in enumerate(class_names):
        binary_mask = (y_encoded == i)
        if binary_mask.sum() == 0:
            continue

        best_f1 = -1.0
        best_record: PerDiseaseBestRecord | None = None

        for model_name in trained_models:
            y_pred = predictions[model_name]
            precision = precision_score(y_encoded, y_pred, labels=[i], average="micro", zero_division=0)
            recall = recall_score(y_encoded, y_pred, labels=[i], average="micro", zero_division=0)
            f1 = f1_score(y_encoded, y_pred, labels=[i], average="micro", zero_division=0)

            if f1 > best_f1 or (best_record is not None and f1 == best_f1 and precision > best_record.precision):
                best_f1 = f1
                best_record = PerDiseaseBestRecord(
                    disease_name=disease_name,
                    best_model=model_name,
                    f1_score=round(f1, 4),
                    precision=round(precision, 4),
                    recall=round(recall, 4),
                )

        if best_record is not None:
            results.append(best_record)

    return sorted(results, key=lambda r: r.f1_score)


async def run_pipeline(bus: PipelineEventBus) -> None:
    """Execute the full 7-stage training pipeline."""
    bus.set_status(PipelineStatus.running)

    try:
        # ── Stage 1: Data preparation (no split) ──────────────────────
        logger.info("Stage 1/7: data preparation")
        df = prepare_data()
        logger.info("  Total samples after cleaning: %d", len(df))

        stage1 = StageRecord(
            stage_name="数据准备",
            details={
                "total_samples": len(df),
                "num_classes": df["Disease"].nunique(),
            },
        )
        await bus.publish(StageEvent(stage_name="数据准备", data=stage1))

        # ── Stage 2: Split optimization ───────────────────────────────
        logger.info("Stage 2/7: split optimization")
        optimal_cache, trajectory = await run_split_optimization(
            df,
            search_range=SPLIT_OPTIMIZE_RANGE,
            rounds=SPLIT_OPTIMIZE_ROUNDS,
            bus=bus,
        )

        stage2 = StageRecord(
            stage_name="划分优化",
            details={
                "optimal_test_size": optimal_cache.test_size,
                "candidates": [r.model_dump() for r in trajectory],
                "train_samples": len(optimal_cache.y_train),
                "test_samples": len(optimal_cache.y_test),
                "features": optimal_cache.X_train.shape[1],
            },
        )
        await bus.publish(StageEvent(stage_name="划分优化", data=stage2))

        # Unpack the winning split's cached data
        X_train = optimal_cache.X_train
        X_test = optimal_cache.X_test
        y_train = optimal_cache.y_train
        y_test = optimal_cache.y_test
        trained_models = optimal_cache.trained_models
        all_metrics = optimal_cache.all_metrics
        vectorizer = optimal_cache.vectorizer
        label_encoder = LabelEncoder()
        label_encoder.fit(y_train)

        # ── Stage 3: Model training ───────────────────────────────────
        logger.info("Stage 3/7: model training (cached from optimization)")

        # Persist individual models (skipped during optimization)
        for name, model in trained_models.items():
            save_model(model, name)
            logger.info("  %s: acc=%.4f  macro_f1=%.4f",
                        name, all_metrics[name].accuracy, all_metrics[name].macro_f1)

        stage3 = StageRecord(
            stage_name="模型训练",
            model_metrics=all_metrics,
        )
        await bus.publish(StageEvent(stage_name="模型训练", data=stage3))

        # ── Stage 4: Compare & select best ────────────────────────────
        logger.info("Stage 4/7: comparison")
        best_name, best_model, best_metrics = _select_best(
            all_metrics, trained_models,
        )

        stage4 = StageRecord(
            stage_name="对比",
            details={
                "best_model": best_name,
                "comparison": {k: v.model_dump() for k, v in all_metrics.items()},
            },
        )
        await bus.publish(StageEvent(stage_name="对比", data=stage4))

        # ── Stage 5: Per-disease best model analysis ────────────────────
        logger.info("Stage 5/7: per-disease best model analysis")
        per_disease_results = _analyze_per_disease_best(
            trained_models, X_test, y_test, label_encoder,
        )

        stage5 = StageRecord(
            stage_name="单病评估",
            details={
                "per_disease_best_models": [
                    r.model_dump() for r in per_disease_results
                ],
            },
        )
        await bus.publish(StageEvent(stage_name="单病评估", data=stage5))

        # ── Stage 6: Validation ───────────────────────────────────────
        logger.info("Stage 6/7: validation")
        y_pred_best = label_encoder.inverse_transform(
            best_model.predict(X_test),
        )

        stage6 = StageRecord(
            stage_name="验证",
            best_model=best_name,
            classification_report=classification_report(y_test, y_pred_best),
            confusion_matrix=confusion_matrix(y_test, y_pred_best).tolist(),
            model_metrics={best_name: best_metrics},
        )
        await bus.publish(StageEvent(stage_name="验证", data=stage6))

        # ── Stage 7: Persist ──────────────────────────────────────────
        logger.info("Stage 7/7: persistence")
        save_best_model(best_model)
        save_vectorizer(vectorizer)
        save_label_encoder(label_encoder)
        logger.info("Pipeline complete, best model: %s", best_name)

        await bus.publish(
            DoneEvent(
                best_model=best_name,
                metrics=best_metrics.model_dump(),
            ),
        )
        bus.set_status(PipelineStatus.done)

    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline failed: %s", exc)
        await bus.publish(
            ErrorEvent(
                message=str(exc),
                stage="pipeline",
                details=str(exc),
            ),
        )
        bus.set_status(PipelineStatus.error)


def _select_best(
    all_metrics: dict[str, ModelMetrics],
    trained_models: dict[str, object],
) -> tuple[str, object, ModelMetrics]:
    """Select best model by macro_f1 (tie-break: accuracy)."""
    def sort_key(item):
        name, m = item
        return (m.macro_f1, m.accuracy)

    best_name, best_metrics = max(all_metrics.items(), key=sort_key)
    best_model = trained_models[best_name]
    return best_name, best_model, best_metrics
