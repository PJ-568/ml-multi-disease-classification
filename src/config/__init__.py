"""Application configuration constants."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "Diseases_Dataset_dhivyeshrk.parquet"
DATASET_HF_REPO = "kamruzzaman-asif/Diseases_Dataset"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FLOW_RECORD_PATH = ARTIFACTS_DIR / "flow_record.json"
ANALYSIS_CACHE_PATH = ARTIFACTS_DIR / "analysis_cache.json"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.joblib"
ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.joblib"

# ── Pipeline ────────────────────────────────────────────────────────────────
MIN_SAMPLES_PER_CLASS = 1000
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ── Split optimization ─────────────────────────────────────────────────────
SPLIT_OPTIMIZE_RANGE = (0.10, 0.30)  # 搜索范围
SPLIT_OPTIMIZE_ROUNDS = 3             # 二分轮数

# ── Model registry ──────────────────────────────────────────────────────────
MODEL_NAMES = [
    "逻辑回归",
    "决策树",
    "随机森林",
    "支持向量机",
    "XGBoost",
]

MODEL_FILENAMES = {
    "逻辑回归": "logistic_regression.joblib",
    "决策树": "decision_tree.joblib",
    "随机森林": "random_forest.joblib",
    "支持向量机": "support_vector_machine.joblib",
    "XGBoost": "xgboost.joblib",
}
