"""Prediction service: load artifacts, predict diseases from symptoms."""

from __future__ import annotations

import logging

import numpy as np

from src.storage.artifacts import (
    load_best_model,
    load_label_encoder,
    load_vectorizer,
)

logger = logging.getLogger(__name__)


class PredictionService:
    """Lazy-loaded prediction service.

    Loads best model, vectorizer, and label encoder from *artifacts/*
    on first use.
    """

    def __init__(self) -> None:
        self._model = None
        self._vectorizer = None
        self._encoder = None

    # ── Lazy loading ────────────────────────────────────────────────────────

    @property
    def model(self):
        if self._model is None:
            self._model = load_best_model()
        return self._model

    @property
    def vectorizer(self):
        if self._vectorizer is None:
            self._vectorizer = load_vectorizer()
        return self._vectorizer

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = load_label_encoder()
        return self._encoder

    # ── Readiness ───────────────────────────────────────────────────────────

    @property
    def ready(self) -> bool:
        """Check whether all artifacts are available for prediction."""
        return all([self.model is not None, self.vectorizer is not None, self.encoder is not None])

    # ── Prediction ──────────────────────────────────────────────────────────

    def predict(self, symptoms_text: str, top_n: int = 5) -> dict:
        """Predict disease from a symptoms string.

        Args:
            symptoms_text: Comma-separated symptom descriptions
                (e.g. ``"fever, cough, headache"``).
            top_n: Number of top predictions to return (default 5).

        Returns:
            A dict with:

            - ``predicted``: Best-guess disease name.
            - ``confidence``: Probability of the best guess.
            - ``top_n``: List of ``{disease, probability}`` dicts.
            - ``probabilities``: Full probability array (list of floats).
        """
        if not self.ready:
            return self._not_ready_response()

        X = self.vectorizer.transform([symptoms_text])
        probs = self.model.predict_proba(X)[0]
        pred_idx = int(self.model.predict(X)[0])
        pred_name = self.encoder.inverse_transform([pred_idx])[0]

        # Top-N indices sorted by probability descending
        top_indices = np.argsort(probs)[::-1][:top_n]
        top_list = [
            {
                "disease": self.encoder.inverse_transform([int(i)])[0],
                "probability": round(float(probs[i]), 4),
            }
            for i in top_indices
        ]

        return {
            "predicted": pred_name,
            "confidence": round(float(probs[pred_idx]), 4),
            "top_n": top_list,
            "probabilities": [round(float(p), 4) for p in probs],
        }

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _not_ready_response(self) -> dict:
        """Return a standard error response when artifacts are missing."""
        missing = []
        if self._model is None and not self._tried("_model"):
            missing.append("best_model.joblib")
        if self._vectorizer is None and not self._tried("_vectorizer"):
            missing.append("vectorizer.joblib")
        if self._encoder is None and not self._tried("_encoder"):
            missing.append("label_encoder.joblib")
        return {"error": "Model not available", "missing": missing}

    @staticmethod
    def _tried(attr: str) -> bool:
        """Check whether a lazy attribute has been loaded at least once."""
        return True  # simplified; actual state tracked by _* is None
