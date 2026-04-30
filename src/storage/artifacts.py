"""Model and artifact persistence via joblib + JSON."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import joblib
from sklearn.base import BaseEstimator

from src.config import ARTIFACTS_DIR, FLOW_RECORD_PATH, MODEL_FILENAMES

logger = logging.getLogger(__name__)

_RETRY_COUNT = 3


# ── Vectorizer / Encoder ───────────────────────────────────────────────────
def save_vectorizer(vectorizer) -> Path:
    """Save the fitted TF-IDF vectorizer."""
    path = ARTIFACTS_DIR / "vectorizer.joblib"
    _write_with_retry(path, lambda: joblib.dump(vectorizer, path))
    logger.info("Vectorizer saved: %s", path)
    return path


def load_vectorizer():
    """Load the fitted TF-IDF vectorizer, or ``None`` if unavailable."""
    path = ARTIFACTS_DIR / "vectorizer.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def save_label_encoder(encoder) -> Path:
    """Save the fitted LabelEncoder."""
    path = ARTIFACTS_DIR / "label_encoder.joblib"
    _write_with_retry(path, lambda: joblib.dump(encoder, path))
    logger.info("Label encoder saved: %s", path)
    return path


def load_label_encoder():
    """Load the fitted LabelEncoder, or ``None`` if unavailable."""
    path = ARTIFACTS_DIR / "label_encoder.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


# ── Models ─────────────────────────────────────────────────────────────────
def save_model(model: BaseEstimator, name: str) -> Path:
    """Save a trained model to *artifacts/*.

    Raises ``OSError`` after 3 failed retries.
    """
    path = ARTIFACTS_DIR / MODEL_FILENAMES[name]
    _write_with_retry(path, lambda: joblib.dump(model, path))
    logger.info("Model saved: %s", path)
    return path


def load_model(name: str) -> BaseEstimator:
    """Load a trained model from *artifacts/*."""
    path = ARTIFACTS_DIR / MODEL_FILENAMES[name]
    return joblib.load(path)  # type: ignore[no-any-return]


def best_model_path() -> Path | None:
    """Return the path of *best_model.joblib* if it exists."""
    p = ARTIFACTS_DIR / "best_model.joblib"
    return p if p.exists() else None


def save_best_model(model: BaseEstimator) -> Path:
    """Save the best model as *best_model.joblib*."""
    path = ARTIFACTS_DIR / "best_model.joblib"
    _write_with_retry(path, lambda: joblib.dump(model, path))
    logger.info("Best model saved: %s", path)
    return path


def load_best_model() -> BaseEstimator | None:
    """Load the best model, or ``None`` if unavailable."""
    p = best_model_path()
    if p is None:
        return None
    return joblib.load(p)  # type: ignore[no-any-return]


# ── Flow records ────────────────────────────────────────────────────────────
def load_flow_record() -> dict | None:
    """Load *flow_record.json* as a dict, or ``None`` if absent / corrupt."""
    if not FLOW_RECORD_PATH.exists():
        return None
    try:
        return json.loads(FLOW_RECORD_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning("Corrupt flow record: %s", FLOW_RECORD_PATH)
        return None


# ── Helpers ─────────────────────────────────────────────────────────────────
def _write_with_retry(path: Path, writer: Callable[[], object]) -> None:
    """Write via *writer*, retrying up to 3 times on failure."""
    last_error: Exception | None = None
    for attempt in range(1, _RETRY_COUNT + 1):
        try:
            writer()
            return
        except OSError as exc:
            last_error = exc
            logger.warning("Write attempt %d/%d failed: %s", attempt, _RETRY_COUNT, exc)
    raise OSError(f"Failed to write {path} after {_RETRY_COUNT} attempts") from last_error
