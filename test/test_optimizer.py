"""Tests for the split optimizer module."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import MODEL_NAMES
from src.models.schemas import ModelMetrics
from src.pipeline.optimizer import OptimizationCache, SplitCandidateRecord


class TestSplitCandidateRecord:
    """Verify the record schema."""

    def test_basic_record(self):
        metrics = {
            name: ModelMetrics(
                accuracy=0.9,
                macro_f1=0.89,
                weighted_f1=0.88,
                weighted_accuracy=0.9,
                weighted_recall=0.89,
                top3_accuracy=0.98,
                top5_accuracy=0.99,
            )
            for name in MODEL_NAMES
        }
        record = SplitCandidateRecord(
            test_size=0.2,
            best_model="逻辑回归",
            best_macro_f1=0.89,
            all_metrics=metrics,
        )
        assert record.test_size == 0.2
        assert record.best_model == "逻辑回归"
        assert record.best_macro_f1 == 0.89
        assert len(record.all_metrics) == len(MODEL_NAMES)
        # Verify all_metrics are valid ModelMetrics
        for name, m in record.all_metrics.items():
            assert isinstance(m, ModelMetrics)
            assert m.accuracy == 0.9


import numpy as np


class TestOptimizationCache:
    """Verify the cache dataclass."""

    def test_cache_holds_data(self):
        metrics = {
            name: ModelMetrics(
                accuracy=0.9,
                macro_f1=0.89,
                weighted_f1=0.88,
                weighted_accuracy=0.9,
                weighted_recall=0.89,
                top3_accuracy=0.98,
                top5_accuracy=0.99,
            )
            for name in MODEL_NAMES
        }

        cache = OptimizationCache(
            test_size=0.2,
            X_train=np.array([[1, 2], [3, 4]]),
            X_test=np.array([[5, 6]]),
            y_train=pd.Series(["a", "b"]),
            y_test=pd.Series(["a"]),
            trained_models={},
            all_metrics=metrics,
        )
        assert cache.test_size == 0.2
        assert cache.X_train.shape == (2, 2)
        assert cache.X_test.shape == (1, 2)
        assert len(cache.y_train) == 2
        assert len(cache.all_metrics) == len(MODEL_NAMES)


class TestHelpersWithDummyModel:
    """Quick smoke test for _top_n_accuracy with a dummy classifier."""

    def test_top_n_accuracy_when_predict_proba_available(self):
        import numpy as np
        from sklearn.dummy import DummyClassifier

        from src.pipeline.optimizer import _top_n_accuracy

        # DummyClassifier(strategy="prior") has predict_proba
        rng = np.random.RandomState(42)
        X = rng.randn(20, 4)
        y = np.array([0, 1] * 10)

        model = DummyClassifier(strategy="stratified", random_state=42)
        model.fit(X, y)

        # Should return a float between 0 and 1
        result = _top_n_accuracy(model, X, y, n=1)
        assert 0.0 <= result <= 1.0
        assert isinstance(result, float)


class _FixedPredictor:
    """Minimal sklearn-like predictor returning fixed labels for testing."""
    def __init__(self, predictions):
        self.predictions = predictions
    def predict(self, X):
        return self.predictions.copy()


def test_per_disease_best_model_basic():
    """_analyze_per_disease_best should return correct records."""
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder

    from src.pipeline.runner import _analyze_per_disease_best

    X = np.array([[0], [1], [2], [3]])
    y = pd.Series(["A", "B", "A", "B"])

    le = LabelEncoder()
    le.fit(y)

    # m1 always predicts A (class 0): perfect for A, terrible for B
    # m2 always predicts B (class 1): terrible for A, perfect for B
    m1 = _FixedPredictor(np.array([0, 0, 0, 0]))
    m2 = _FixedPredictor(np.array([1, 1, 1, 1]))

    trained = {"always_A": m1, "always_B": m2}
    results = _analyze_per_disease_best(trained, X, y, le)

    assert len(results) == 2
    best_for_a = [r for r in results if r.disease_name == "A"][0]
    best_for_b = [r for r in results if r.disease_name == "B"][0]

    # Disease A: always_A predicts correctly for both A samples (recall=1.0),
    #            but also predicts A for B samples (precision=2/4=0.5)
    assert best_for_a.best_model == "always_A", f"Expected always_A for A, got {best_for_a.best_model}"
    assert best_for_a.f1_score == pytest.approx(2 / 3, abs=1e-4)
    assert best_for_a.precision == pytest.approx(0.5, abs=1e-4)
    assert best_for_a.recall == pytest.approx(1.0, abs=1e-4)

    # Disease B: always_B predicts correctly for both B samples (recall=1.0),
    #            but also predicts B for A samples (precision=2/4=0.5)
    assert best_for_b.best_model == "always_B", f"Expected always_B for B, got {best_for_b.best_model}"
    assert best_for_b.f1_score == pytest.approx(2 / 3, abs=1e-4)
    assert best_for_b.precision == pytest.approx(0.5, abs=1e-4)
    assert best_for_b.recall == pytest.approx(1.0, abs=1e-4)
