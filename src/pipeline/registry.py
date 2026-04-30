"""Model registry: factory functions for 5 classifiers."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import MODEL_NAMES, RANDOM_STATE


def build_logistic_regression() -> LogisticRegression:
    return LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_decision_tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=RANDOM_STATE)


def build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)


def build_svm() -> LinearSVC:
    return LinearSVC(random_state=RANDOM_STATE, dual="auto")


def build_xgboost() -> XGBClassifier:
    return XGBClassifier(
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )


_MODEL_BUILDERS = {
    "逻辑回归": build_logistic_regression,
    "决策树": build_decision_tree,
    "随机森林": build_random_forest,
    "支持向量机": build_svm,
    "XGBoost": build_xgboost,
}


def get_model(name: str):
    """Return a fresh untrained model instance by its Chinese name."""
    builder = _MODEL_BUILDERS.get(name)
    if builder is None:
        msg = f"Unknown model: {name!r}. Available: {list(_MODEL_BUILDERS)}"
        raise KeyError(msg)
    return builder()
