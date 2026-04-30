"""Data loading, filtering, cleaning, analysis, and train/test splitting."""

from __future__ import annotations

import logging
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src.models.schemas import DatasetAnalysis

from src.config import (
    DATASET_PATH,
    DATASET_HF_REPO,
    MIN_SAMPLES_PER_CLASS,
    RANDOM_STATE,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)


def load_dataset() -> pd.DataFrame:
    """Load the parquet dataset, downloading from Hugging Face if missing."""
    if not DATASET_PATH.exists():
        logger.info("Dataset not found, downloading from HF: %s", DATASET_HF_REPO)
        _download_from_hf()

    df = pd.read_parquet(DATASET_PATH)
    logger.info("Loaded dataset: %s rows, %s columns", len(df), len(df.columns))
    return df


def _download_from_hf() -> None:
    """Download dataset from Hugging Face Datasets."""
    # lazy import to avoid hard dependency when dataset exists
    try:
        import datasets  # type: ignore[import-untyped]
    except ImportError:
        import subprocess
        import sys

        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "datasets"],
        )
        import datasets  # type: ignore[import-untyped]

    ds = datasets.load_dataset(DATASET_HF_REPO, split="train")
    df = ds.to_pandas()
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATASET_PATH, index=False)
    logger.info("Downloaded and saved dataset to %s", DATASET_PATH)


def filter_min_samples(
    df: pd.DataFrame,
    target_col: str = "Disease",
    min_samples: int = MIN_SAMPLES_PER_CLASS,
) -> pd.DataFrame:
    """Keep only classes with at least *min_samples* rows."""
    counts = df[target_col].value_counts()
    valid_classes = counts[counts >= min_samples].index
    filtered = df[df[target_col].isin(valid_classes)].copy()
    logger.info(
        "Filtered: %d classes remain (≥%d samples), %d rows",
        len(valid_classes),
        min_samples,
        len(filtered),
    )
    return filtered


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows and drop the unused *Treatments* column."""
    before = len(df)
    df = df.drop_duplicates().copy()
    after = len(df)
    logger.info("Dropped %d duplicate rows", before - after)

    if "Treatments" in df.columns:
        df = df.drop(columns=["Treatments"])
    return df


def vectorize_and_split(
    df: pd.DataFrame,
    text_col: str = "Symptoms",
    target_col: str = "Disease",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple:
    """TF-IDF vectorize symptoms, then stratified train/test split.

    Returns ``(X_train, X_test, y_train, y_test, vectorizer)``.
    """
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df[text_col])

    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    logger.info(
        "Split: train=%d, test=%d, classes=%d",
        X_train.shape[0],
        X_test.shape[0],
        y.nunique(),
    )
    return X_train, X_test, y_train, y_test, vectorizer


_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "in", "to", "for", "with",
    "on", "at", "by", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "not", "no",
    "but", "if", "so", "as", "than", "that", "it", "its",
    "between", "after", "before", "during", "without", "within",
    "about", "above", "across", "after", "against", "along", "among",
    "around", "before", "behind", "below", "beneath", "beside",
    "beyond", "despite", "down", "except", "from", "inside", "into",
    "near", "off", "onto", "out", "outside", "over", "through",
    "toward", "towards", "under", "until", "up", "upon", "via",
    "due", "also", "just", "such", "more", "very", "even", "still",
    "only", "too", "much", "many", "some", "any", "all", "both",
    "each", "few", "most", "other", "another", "several",
    "both", "either", "neither", "every", "own", "same",
    "can", "may", "will", "shall", "could", "might", "would", "should",
    "must", "need", "dare", "used", "ought",
})


def analyze_dataset(df: pd.DataFrame) -> DatasetAnalysis:
    """Compute basic dataset statistics for the analysis endpoint."""
    total_samples = len(df)
    class_distribution = df["Disease"].value_counts().to_dict()
    num_classes = len(class_distribution)

    # Top-10 most frequent symptom words (split by common delimiters)
    all_words: list[str] = []
    for text in df["Symptoms"].dropna():
        all_words.extend(text.replace(",", " ").replace(";", " ").split())
    word_counts = Counter(
        w.strip().lower() for w in all_words
        if w.strip() and len(w.strip()) >= 3 and w.strip().lower() not in _STOP_WORDS
    )
    top_symptoms = word_counts.most_common(10)

    return DatasetAnalysis(
        total_samples=total_samples,
        num_classes=num_classes,
        class_distribution={
            str(k): int(v) for k, v in class_distribution.items()
        },
        top_symptoms=[(str(w), int(c)) for w, c in top_symptoms],
    )


def prepare_data() -> pd.DataFrame:
    """Load → filter → clean, returns full DataFrame (no split)."""
    df = load_dataset()
    df = filter_min_samples(df)
    df = clean_dataset(df)
    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
) -> tuple:
    """TF-IDF vectorize + stratified train/test split with given test_size.

    Returns ``(X_train, X_test, y_train, y_test, vectorizer)``.
    """
    return vectorize_and_split(df, test_size=test_size)


def get_all_symptoms(df: pd.DataFrame | None = None) -> list[str]:
    """Return all unique symptom tokens from the dataset, sorted."""
    if df is None:
        df = load_dataset()
    all_symptoms: set[str] = set()
    for text in df["Symptoms"].dropna():
        for s in text.split(","):
            s = s.strip().lower()
            if s:
                all_symptoms.add(s)
    return sorted(all_symptoms)


# ── Symptom categorization by body part ──────────────────────────────────────
# Priority-ordered list: first keyword match wins.

_BODY_PART_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("头部", ("head", "face", "facial", "jaw")),
    ("眼部", ("eye", "eyelid", "vision", "blind", "lacrimation", "seeing",
              "cloudy", "cross-eyed")),
    ("耳部", ("ear", "hearing", "ringing")),
    ("鼻部", ("nose", "nasal", "sinus", "sneezing", "coryza")),
    ("口腔咽喉", ("mouth", "lip", "tongue", "tooth", "gum", "throat", "hoarse",
                  "speak", "swallow", "tonsil")),
    ("颈部", ("neck",)),
    ("胸部", ("chest", "breast", "nipple", "lung", "cough", "breath",
              "wheez", "hemoptysis", "rib", "apnea")),
    ("心脏", ("heart", "heartbeat", "palpitation")),
    ("腹部", ("abdominal", "abdomen", "belly", "stomach", "bloating",
              "nausea", "vomit")),
    ("消化系统", ("bowel", "stool", "constipation", "diarrhea", "melena",
                  "rectal", "anus", "anal", "regurgitation", "flatulence",
                  "jaundice", "feeding", "spit", "eat")),
    ("背部", ("back", "spine")),
    ("上肢", ("arm", "shoulder", "elbow", "wrist", "hand", "finger",
              "joint")),
    ("下肢", ("leg", "knee", "ankle", "foot", "toe", "hip", "groin",
              "joint")),
    ("皮肤", ("skin", "rash", "lesion", "mole", "wart", "wrinkle", "peel",
              "dry", "itch", "acne", "diaper", "scal", "rough")),
    ("毛发指甲", ("hair", "nail", "scalp")),
    ("泌尿系统", ("urine", "urination", "kidney", "bladder", "hesitancy",
                  "bedwet")),
    ("生殖系统", ("penis", "penile", "scrotum", "testicle", "vaginal",
                  "vulvar", "menstru", "menopau", "pregnancy", "impotence",
                  "infertility", "prostate", "intercourse", "ejaculation",
                  "uterine", "sex")),
    ("骨盆会阴", ("pelvic", "suprapubic", "perine")),
    ("精神心理", ("depress", "anxiety", "anxious", "mood", "anger", "fear",
                  "phobia", "obsession", "compulsion", "delusion",
                  "hallucination", "emotional", "hostile", "self-esteem",
                  "behavior", "temper", "smoking", "hysterical", "antisocial",
                  "alcohol", "drug", "abuse", "psychotic")),
    ("神经系统", ("seizure", "dizziness", "memory", "faint", "paresthesia",
                  "numbness", "sensation", "involuntary", "movement",
                  "sleep", "insomnia", "nightmare", "restless", "slurring",
                  "tremor")),
    ("全身症状", ("fever", "fatigue", "chill", "sweat", "weight", "appetite",
                  "thirst", "weakness", "ache", "allergic", "edema", "flu",
                  "growth", "contracture", "lymphedema", "lymph", "cramp", "spasm",
                  "muscle", "stiff", "circulation", "bone", "side pain",
                  "lower body", "feeling", "hot", "flash")),
]


def get_symptoms_by_category(df: pd.DataFrame | None = None
                             ) -> list[dict[str, object]]:
    """Return symptoms grouped by body part category.

    Each entry is ``{"name": str, "symptoms": list[str]}``.
    Symptoms are assigned to the first matching keyword category (priority
    order). Unmatched symptoms fall into a final ``其他`` category.
    """
    all_symptoms = get_all_symptoms(df)
    assigned: set[str] = set()
    categories: list[dict[str, object]] = []

    for cat_name, keywords in _BODY_PART_KEYWORDS:
        matched: list[str] = []
        symptom_lower = ""
        for symptom in all_symptoms:
            if symptom in assigned:
                continue
            symptom_lower = symptom.lower()
            for kw in keywords:
                if kw in symptom_lower:
                    matched.append(symptom)
                    assigned.add(symptom)
                    break
        if matched:
            categories.append({"name": cat_name, "symptoms": matched})

    # Unmatched symptoms → "其他"
    unmatched = [s for s in all_symptoms if s not in assigned]
    if unmatched:
        categories.append({"name": "其他", "symptoms": unmatched})

    return categories
