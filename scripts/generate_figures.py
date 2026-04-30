"""Generate experiment figures and structured data for the paper's evaluation chapter.

Usage:
    .venv/bin/python scripts/generate_figures.py

Output:
    artifacts/figures/*.png       — 12+ publication-ready charts
    artifacts/experiment_data.json — structured metrics for the paper

Requires:
    matplotlib, seaborn, scikit-learn, pandas
    A completed pipeline run (flow_record.json + *.joblib in artifacts/)
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Lazy imports (heavy dependencies loaded in functions only)
# matplotlib — imported in _setup_plotting
# seaborn — imported in _setup_plotting
# sklearn — imported per-use

ARTIFACTS_DIR = Path("artifacts")
FLOW_RECORD_PATH = ARTIFACTS_DIR / "flow_record.json"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
OUTPUT_DATA_PATH = ARTIFACTS_DIR / "experiment_data.json"

# ── 1. Data loading ──────────────────────────────────────────────────────────


def load_flow_record() -> dict[str, object]:
    """Load and index the pipeline flow record by stage_name."""
    with open(FLOW_RECORD_PATH) as f:
        records = json.load(f)

    index: dict[str, object] = {}
    for r in records:
        if "stage_name" in r:
            index[r["stage_name"]] = r
        elif r.get("type") in ("done", "DONE"):
            index["done"] = r
    return index


def load_artifacts() -> dict[str, object]:
    """Load all saved models and vectorizer from artifacts/."""
    from joblib import load as jload

    models: dict[str, object] = {}
    for path in sorted(ARTIFACTS_DIR.glob("*.joblib")):
        name = path.stem  # e.g. "logistic_regression"
        try:
            models[name] = jload(path)
            size_mb = path.stat().st_size / 1024 / 1024
            logger.info("  Loaded %s (%s, %.1f MB)", name, type(models[name]).__name__, size_mb)
        except Exception as exc:
            logger.warning("  Failed to load %s: %s", name, exc)
    return models


def stage_data(index: dict, name: str) -> dict:
    """Get the data payload for a pipeline stage."""
    r = index.get(name)
    if r is None:
        return {}
    return r.get("data", {}) or {}


def stage_details(index: dict, name: str) -> dict:
    """Get the details dict for a pipeline stage."""
    d = stage_data(index, name)
    return d.get("details", {}) or {}


# ── 2. Metrics computation ────────────────────────────────────────────────────


def compute_per_class_metrics(models: dict, X_test, y_test, label_encoder) -> dict:
    """Compute per-class precision/recall/f1 for all models.

    Returns nested dict: model_name → disease_name → {precision, recall, f1}
    """
    from sklearn.metrics import classification_report

    result: dict[str, dict] = {}
    for model_name, model in models.items():
        try:
            y_pred_enc = model.predict(X_test)
            y_pred = label_encoder.inverse_transform(y_pred_enc)
            report = classification_report(
                y_test, y_pred, output_dict=True, zero_division=0,
            )
            per_class = {
                k: {
                    "precision": round(v["precision"], 4),
                    "recall": round(v["recall"], 4),
                    "f1": round(v["f1-score"], 4),
                }
                for k, v in report.items()
                if isinstance(v, dict) and "f1-score" in v
            }
            result[model_name] = per_class
        except Exception as exc:
            logger.warning("  %s failed: %s", model_name, exc)
    return result


# ── 3. Plotting ───────────────────────────────────────────────────────────────


def _setup_plotting():
    """Configure matplotlib style for publication-ready figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(
        style="whitegrid",
        context="paper",
        font_scale=0.9,
        rc={
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.sans-serif": [
                "Maple Mono NF CN",
                "SimHei",
                "Microsoft YaHei",
                "SimSun",
                "DejaVu Sans",
            ],
            "axes.edgecolor": "#cccccc",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 1.5,
        },
    )

    return plt, sns


def _save(fig, plt, name: str):
    """Save figure to figures directory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path)
    logger.info("  Saved %s (%.1f KB)", name, path.stat().st_size / 1024)
    plt.close(fig)


# ── 3a. Model comparison charts ─────────────────────────────────────────────


def plot_model_comparison_bar(comparison: dict, best_model: str, plt, sns):
    """Grouped bar chart: 5 models × 7 metrics."""
    metrics_order = [
        "accuracy", "macro_f1",
        "weighted_f1", "weighted_accuracy", "weighted_recall",
        "top3_accuracy", "top5_accuracy",
    ]
    labels_map = {
        "accuracy": "准确率", "macro_f1": "Macro F1",
        "weighted_f1": "Weighted F1", "weighted_accuracy": "加权准确率",
        "weighted_recall": "加权召回率", "top3_accuracy": "Top-3 准确率",
        "top5_accuracy": "Top-5 准确率",
    }

    model_names = list(comparison.keys())
    x = np.arange(len(metrics_order))
    n_models = len(model_names)
    bar_width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#2c3e50", "#7f8c8d", "#bdc3c7", "#34495e", "#95a5a6"]

    for i, name in enumerate(model_names):
        vals = [comparison[name].get(m, 0) * 100 for m in metrics_order]
        offset = (i - (n_models - 1) / 2) * bar_width
        bars = ax.bar(x + offset, vals, bar_width, label=name,
                      color=colors[i % len(colors)], edgecolor="white", linewidth=0.3)
        # Bold the best model's bars
        if name == best_model:
            for bar in bars:
                bar.set_linewidth(1.0)
                bar.set_edgecolor("#111111")

    ax.set_xticks(x)
    ax.set_xticklabels([labels_map.get(m, m) for m in metrics_order], fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("得分 (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.set_title("各模型全局性能指标对比", fontsize=12, fontweight="bold", pad=12)
    _save(fig, plt, "01_model_comparison_bar.png")
    return fig


def plot_model_comparison_radar(comparison: dict, best_model: str, plt, sns):
    """Radar chart for all models."""
    metrics_order = [
        "accuracy", "macro_f1",
        "weighted_f1", "weighted_recall",
        "top3_accuracy", "top5_accuracy",
    ]
    labels_map = {
        "accuracy": "准确率", "macro_f1": "Macro F1",
        "weighted_f1": "Weighted F1",
        "weighted_recall": "加权召回率",
        "top3_accuracy": "Top-3 准确率", "top5_accuracy": "Top-5 准确率",
    }

    categories = [labels_map.get(m, m) for m in metrics_order]
    n_cat = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cat, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    colors = ["#2c3e50", "#7f8c8d", "#bdc3c7", "#34495e", "#95a5a6"]

    for i, (name, metrics) in enumerate(comparison.items()):
        vals = [metrics.get(m, 0) * 100 for m in metrics_order]
        vals += vals[:1]
        ls = "-" if name == best_model else "--"
        lw = 2.5 if name == best_model else 1.2
        ax.plot(angles, vals, ls=ls, lw=lw, label=name, color=colors[i % len(colors)])
        ax.fill(angles, vals, alpha=0.03, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=8)
    all_vals = [metrics.get(m, 0) * 100 for metrics in comparison.values() for m in metrics_order]
    ymin = min(all_vals) - 2
    ax.set_ylim(ymin, 100)
    ax.set_title("各模型雷达图对比", fontsize=12, fontweight="bold", pad=20)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.25, 1.0))
    _save(fig, plt, "02_model_comparison_radar.png")
    return fig


# ── 3b. Split trajectory ────────────────────────────────────────────────────


def plot_split_trajectory(candidates: list[dict], plt, sns):
    """Test_size vs best Macro F1 — optimization path."""
    sizes = [c["test_size"] for c in candidates]
    best_f1 = [c["best_macro_f1"] for c in candidates]
    best_models = [c["best_model"] for c in candidates]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sizes, best_f1, "o-", color="#2c3e50", lw=2, markersize=8, zorder=3)
    # Annotate each point
    for s, f1, model in zip(sizes, best_f1, best_models):
        ax.annotate(f"{model}\nf1={f1:.4f}", (s, f1),
                    textcoords="offset points", xytext=(0, 12),
                    fontsize=7, ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f0f0",
                              edgecolor="#cccccc", linewidth=0.5))

    ax.set_xlabel("测试集比例")
    ax.set_ylabel("最佳 Macro F1")
    ax.set_title("划分比例优化轨迹", fontsize=12, fontweight="bold", pad=12)
    _save(fig, plt, "03_split_trajectory.png")
    return fig


# ── 3c. Per-disease analysis ─────────────────────────────────────────────────


def plot_per_disease_best_distribution(per_disease: list[dict], plt, sns):
    """How many diseases each model is best at."""
    counts = Counter(r["best_model"] for r in per_disease)
    names, values = zip(*counts.most_common()) if counts else ([], [])

    colors = ["#2c3e50", "#7f8c8d", "#bdc3c7", "#34495e", "#95a5a6"][:len(names)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(range(len(names)), values, color=colors, edgecolor="white", height=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=10, fontweight="bold")

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("疾病数量")
    ax.set_title("各模型最优疾病数量分布", fontsize=12, fontweight="bold", pad=12)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.15)
    _save(fig, plt, "04_per_disease_best_distribution.png")
    return fig


def plot_per_disease_f1_sorted(per_disease: list[dict], plt, sns):
    """All 37 diseases sorted by best-model F1."""
    names = [r["disease_name"] for r in per_disease]
    f1 = [r["f1_score"] for r in per_disease]
    colors = ["#c0392b" if v < 0.85 else "#2c3e50" for v in f1]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(names)), f1, color=colors, height=0.7, edgecolor="white", linewidth=0.3)
    ax.axvline(x=0.85, color="#e74c3c", ls="--", lw=0.8, alpha=0.5, label="F1=0.85 阈值")

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("F1 分数")
    ax.set_title("各疾病最优模型 F1 分数（升序）", fontsize=12, fontweight="bold", pad=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, plt, "05_per_disease_f1_sorted.png")
    return fig


def plot_per_disease_all_models_f1(per_class: dict, plt, top_n: int = 20, sns=None):
    """For top-N worst diseases, show all 5 models' F1 side-by-side.

    Uses the best-model rankings from per_disease_best_models to identify
    the worst-performing diseases.
    """
    # Get worst diseases by best-model f1 — sorted ascending from flow_record
    best = per_class  # best record per disease from the "单病评估" stage

    # Determine worst diseases by averaging across all models
    model_names = list(per_class.keys())
    disease_f1_avg: dict[str, float] = {}
    for disease in next(iter(per_class.values())):
        f1_vals = []
        for m in model_names:
            if disease in per_class.get(m, {}):
                f1_vals.append(per_class[m][disease]["f1"])
        if f1_vals:
            disease_f1_avg[disease] = np.mean(f1_vals)

    worst = sorted(disease_f1_avg.items(), key=lambda x: x[1])[:top_n]
    worst_diseases = [w[0] for w in worst]

    x = np.arange(len(worst_diseases))
    n_models = len(model_names)
    bar_width = 0.8 / n_models
    colors = ["#2c3e50", "#7f8c8d", "#bdc3c7", "#34495e", "#95a5a6"]

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, name in enumerate(model_names):
        vals = []
        for d in worst_diseases:
            entry = per_class.get(name, {}).get(d, {})
            vals.append(entry.get("f1", 0))
        offset = (i - (n_models - 1) / 2) * bar_width
        ax.bar(x + offset, vals, bar_width, label=name,
               color=colors[i % len(colors)], edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(worst_diseases, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("F1 分数")
    ax.set_title(f"Top-{top_n} 最难疾病：各模型 F1 对比", fontsize=12, fontweight="bold", pad=12)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.set_ylim(0, 1.02)
    _save(fig, plt, "06_per_disease_all_models_f1.png")
    return fig


# ── 3d. Confusion matrix ────────────────────────────────────────────────────


def plot_confusion_matrix_full(cm: list[list[int]], class_names: list[str],
                               best_model_name: str, plt, sns):
    """Full 37×37 confusion matrix heatmap (downsampled for readability)."""
    cm_arr = np.array(cm)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm_arr, annot=False, fmt="d", cmap="Greys", cbar=True,
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.1, linecolor="#eeeeee", ax=ax,
                cbar_kws={"shrink": 0.6})
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"混淆矩阵（{best_model_name} — 测试集 {cm_arr.shape[0]} 类）",
                 fontsize=11, fontweight="bold", pad=12)
    ax.tick_params(axis="x", labelsize=4, rotation=90)
    ax.tick_params(axis="y", labelsize=4)
    _save(fig, plt, "08_confusion_matrix_full.png")
    return fig


def plot_confusion_matrix_top20(cm: list[list[int]], class_names: list[str],
                                 best_model_name: str, plt, sns):
    """Confusion matrix for the 20 most frequent classes only."""
    cm_arr = np.array(cm)

    # Keep only top-20 classes by frequency in true labels (diagonal)
    diag_counts = np.diag(cm_arr)
    top20_idx = np.argsort(-diag_counts)[:20]
    top20_idx.sort()

    cm_top = cm_arr[np.ix_(top20_idx, top20_idx)]
    top_names = [class_names[i] for i in top20_idx]

    fig, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(cm_top, annot=True, fmt="d", cmap="Greys", cbar=True,
                xticklabels=top_names, yticklabels=top_names,
                linewidths=0.3, linecolor="#dddddd", ax=ax,
                cbar_kws={"shrink": 0.6})
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"混淆矩阵 Top-20（{best_model_name}）",
                 fontsize=11, fontweight="bold", pad=12)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.set_xticklabels(top_names, ha="right")
    ax.tick_params(axis="y", labelsize=7)
    _save(fig, plt, "09_confusion_matrix_top20.png")
    return fig


def plot_high_confusion_pairs(cm: list[list[int]], class_names: list[str],
                                plt, top_n: int = 20, sns=None):
    """Most confused pairs (highest off-diagonal confusion counts)."""
    cm_arr = np.array(cm)
    n = cm_arr.shape[0]

    pairs: list[tuple[int, int, int]] = []
    for i in range(n):
        for j in range(n):
            if i != j:
                pairs.append((i, j, cm_arr[i, j]))

    pairs.sort(key=lambda x: -x[2])
    top_pairs = pairs[:top_n]

    labels = [f"{class_names[i]} / {class_names[j]}" for i, j, _ in top_pairs]
    values = [v for _, _, v in top_pairs]

    colors = ["#c0392b" if v >= 10 else "#2c3e50" for v in values]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(range(len(labels)), values, color=colors, edgecolor="white", height=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=8)

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("误判次数")
    ax.set_title("Top-20 高频混淆对", fontsize=12, fontweight="bold", pad=12)
    ax.invert_yaxis()
    _save(fig, plt, "10_confusion_matrix_high_confusion.png")
    return fig


# ── 3e. Top-N accuracy ──────────────────────────────────────────────────────


def plot_top_n_accuracy(comparison: dict, plt, sns):
    """Top-1, Top-3, Top-5 accuracy for each model."""
    model_names = list(comparison.keys())
    top1 = [comparison[m].get("accuracy", 0) * 100 for m in model_names]
    top3 = [comparison[m].get("top3_accuracy", 0) * 100 for m in model_names]
    top5 = [comparison[m].get("top5_accuracy", 0) * 100 for m in model_names]

    x = np.arange(len(model_names))
    bar_width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - bar_width, top1, bar_width, label="Top-1 (准确率)", color="#2c3e50", edgecolor="white")
    ax.bar(x, top3, bar_width, label="Top-3 准确率", color="#7f8c8d", edgecolor="white")
    ax.bar(x + bar_width, top5, bar_width, label="Top-5 准确率", color="#bdc3c7", edgecolor="white")

    # Annotate values
    for i in range(len(model_names)):
        for vals, offset in [(top1, -bar_width), (top3, 0), (top5, bar_width)]:
            ax.text(i + offset, vals[i] + 0.5, f"{vals[i]:.1f}",
                    ha="center", va="bottom", fontsize=6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=9)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("各模型 Top-N 准确率对比", fontsize=12, fontweight="bold", pad=12)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    _save(fig, plt, "11_top_n_accuracy.png")
    return fig


# ── 3f. Per-class F1 histogram ──────────────────────────────────────────────


def plot_per_class_f1_histogram(per_class_best_model: dict, plt, sns):
    """Histogram of per-class F1 scores for the best model."""
    f1_vals = [v.get("f1", 0) for v in per_class_best_model.values()]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(f1_vals, bins=20, color="#2c3e50", edgecolor="white", linewidth=0.5)
    ax.axvline(x=np.mean(f1_vals), color="#e74c3c", ls="--", lw=1.5,
               label=f"平均 F1 = {np.mean(f1_vals):.4f}")
    ax.axvline(x=np.median(f1_vals), color="#2980b9", ls=":", lw=1.5,
               label=f"中位数 F1 = {np.median(f1_vals):.4f}")

    ax.set_xlabel("F1 分数")
    ax.set_ylabel("疾病数量")
    ax.set_title("最佳模型各类别 F1 分布直方图", fontsize=12, fontweight="bold", pad=12)
    ax.legend(fontsize=8)
    _save(fig, plt, "12_per_class_f1_histogram.png")
    return fig


# ── 4. Experiment data persistence ──────────────────────────────────────────


def build_experiment_data(index: dict, comparison: dict, per_disease: list,
                          per_class: dict, best_model: str,
                          candidates: list, cm: list, class_names: list,
                          model_names_short: list[str]) -> dict:
    """Assemble a structured JSON with all experiment results for the paper."""
    # Model name mapping from short to display
    display_names = {
        "logistic_regression": "逻辑回归",
        "decision_tree": "决策树",
        "random_forest": "随机森林",
        "support_vector_machine": "支持向量机",
        "xgboost": "XGBoost",
        "vectorizer": "向量化器",
        "label_encoder": "标签编码器",
        "best_model": "最优模型",
    }

    # Global metrics
    global_metrics = {}
    for short, display in display_names.items():
        if display in comparison:
            global_metrics[display] = comparison[display]
    if best_model in comparison:
        global_metrics["_best_model"] = best_model

    # Per-disease summary
    disease_summary = [
        {
            "disease": r["disease_name"],
            "best_model": r["best_model"],
            "f1_score": r["f1_score"],
            "precision": r["precision"],
            "recall": r["recall"],
        }
        for r in per_disease
    ]

    # Model win counts
    win_counts = dict(Counter(r["best_model"] for r in per_disease))

    # Split trajectory
    trajectory = [
        {
            "test_size": c["test_size"],
            "best_model": c["best_model"],
            "best_macro_f1": c["best_macro_f1"],
        }
        for c in candidates
    ]

    # High-confusion pairs
    cm_arr = np.array(cm)
    confusion_pairs: list[dict] = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm_arr[i, j] > 0:
                confusion_pairs.append({
                    "true": class_names[i],
                    "predicted": class_names[j],
                    "count": int(cm_arr[i, j]),
                })
    confusion_pairs.sort(key=lambda x: -x["count"])

    return {
        "environment": {
            "python": sys.version,
            "total_samples": stage_details(index, "数据准备").get("total_samples"),
            "num_classes": stage_details(index, "数据准备").get("num_classes"),
            "optimal_test_size": stage_details(index, "划分优化").get("optimal_test_size"),
        },
        "global_metrics": global_metrics,
        "disease_summary": disease_summary,
        "model_win_counts": win_counts,
        "split_trajectory": trajectory,
        "top_confusion_pairs": confusion_pairs[:30],
        "per_class_metrics_all_models": per_class,
    }


# ── 5. Main ──────────────────────────────────────────────────────────────────


def main():
    logger.info("=" * 60)
    logger.info("Experiment figure generator")
    logger.info("=" * 60)

    # ── Load pipeline data ────────────────────────────────────────────────
    logger.info("Loading flow record…")
    index = load_flow_record()
    logger.info("  Stages found: %s", list(index.keys()))

    comparison = stage_details(index, "对比").get("comparison", {})
    best_model = stage_details(index, "对比").get("best_model", "")
    per_disease = stage_details(index, "单病评估").get("per_disease_best_models", [])
    candidates = stage_details(index, "划分优化").get("candidates", [])
    best_model_info = stage_data(index, "验证")

    # Confusion matrix & classification report
    cm_raw = best_model_info.get("confusion_matrix", [])
    class_names = list(best_model_info.get("classification_report", "").split("\n")[2:-5])
    # Extract class names from classification_report string
    report_str = best_model_info.get("classification_report", "")
    class_names_parts = []
    for line in report_str.split("\n")[2:-5]:
        parts = line.split()
        if len(parts) >= 5:
            class_names_parts.append(parts[0])
    if not class_names_parts and cm_raw:
        class_names_parts = [f"Class_{i}" for i in range(len(cm_raw))]

    logger.info("  Models in comparison: %s", list(comparison.keys()))
    logger.info("  Best model: %s", best_model)
    logger.info("  Per-disease entries: %d", len(per_disease))
    logger.info("  Confusion matrix: %d × %d", len(cm_raw), len(cm_raw[0]) if cm_raw else 0)

    # ── Load dataset & models for per-class metrics ─────────────────────
    logger.info("Loading artifacts…")
    artifacts = load_artifacts()

    vectorizer = artifacts.get("vectorizer")
    label_encoder = artifacts.get("label_encoder")

    # Map short names → display names for model dict
    model_name_map = {
        "logistic_regression": "逻辑回归",
        "decision_tree": "决策树",
        "random_forest": "随机森林",
        "support_vector_machine": "支持向量机",
        "xgboost": "XGBoost",
    }
    trained_models: dict[str, object] = {}
    for short, display in model_name_map.items():
        if short in artifacts:
            trained_models[display] = artifacts[short]

    # Prepare test set
    logger.info("Loading dataset and recreating test split…")
    from sklearn.model_selection import train_test_split
    from src.pipeline.data import prepare_data

    df = prepare_data()
    optimal_test_size = stage_details(index, "划分优化").get("optimal_test_size", 0.2)
    logger.info("  Optimal test_size: %.2f", optimal_test_size)
    logger.info("  Total samples: %d", len(df))

    X = vectorizer.transform(df["Symptoms"])
    y = df["Disease"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=optimal_test_size, random_state=42, stratify=y,
    )
    logger.info("  Test set: %d samples", X_test.shape[0])

    # ── Compute per-class metrics for ALL models ─────────────────────────
    if trained_models and label_encoder:
        logger.info("Computing per-class metrics for all models…")
        per_class = compute_per_class_metrics(trained_models, X_test, y_test, label_encoder)
        logger.info("  Models with per-class data: %s", list(per_class.keys()))

        if per_class:
            first_model = next(iter(per_class.values()))
            logger.info("  Diseases per model: %d", len(first_model))

            # Best model's per-class metrics
            per_class_best = per_class.get(best_model, {})
    else:
        per_class = {}
        per_class_best = {}

    # ── Generate figures ─────────────────────────────────────────────────
    logger.info("Setting up plotting…")
    plt, sns = _setup_plotting()
    seed = 42
    np.random.seed(seed)

    logger.info("Generating figures…")

    # 1. Model comparison (needs comparison dict)
    if comparison:
        plot_model_comparison_bar(comparison, best_model, plt, sns)
        plot_model_comparison_radar(comparison, best_model, plt, sns)

    # 2. Split trajectory
    if candidates:
        plot_split_trajectory(candidates, plt, sns)

    # 3. Per-disease analysis
    if per_disease:
        plot_per_disease_best_distribution(per_disease, plt, sns)
        plot_per_disease_f1_sorted(per_disease, plt, sns)

    if per_class:
        plot_per_disease_all_models_f1(per_class, plt, top_n=20)

    # 4. Confusion matrix
    if cm_raw and class_names_parts:
        plot_confusion_matrix_full(cm_raw, class_names_parts, best_model, plt, sns)
        plot_confusion_matrix_top20(cm_raw, class_names_parts, best_model, plt, sns)
        plot_high_confusion_pairs(cm_raw, class_names_parts, plt, top_n=20)

    # 5. Top-N accuracy
    if comparison:
        plot_top_n_accuracy(comparison, plt, sns)

    # 6. Per-class F1 histogram
    if per_class_best:
        plot_per_class_f1_histogram(per_class_best, plt, sns)

    # ── Build experiment data ────────────────────────────────────────────
    logger.info("Building experiment data…")
    exp_data = build_experiment_data(
        index, comparison, per_disease, per_class, best_model,
        candidates, cm_raw, class_names_parts,
        list(model_name_map.keys()),
    )

    with open(OUTPUT_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(exp_data, f, ensure_ascii=False, indent=2)
    size_kb = OUTPUT_DATA_PATH.stat().st_size / 1024
    logger.info("  Saved experiment_data.json (%.1f KB)", size_kb)

    # ── Summary ──────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Done! Generated %d figures in %s",
                len(list(FIGURES_DIR.glob("*.png"))), FIGURES_DIR)
    logger.info("Structured data: %s", OUTPUT_DATA_PATH)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
