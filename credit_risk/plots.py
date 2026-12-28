"""The four figures in the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from credit_risk.features import LABELS

INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
BLUE, PALE_BLUE = "#2563EB", "#BFD3F8"


def _axes(title: str, height: float):
    figure, ax = plt.subplots(figsize=(8, height), dpi=150)
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    ax.set_axisbelow(True)
    return figure, ax


def _save(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def _bars(ax, names, values, labels, highlight=lambda name: True) -> None:
    colors = [BLUE if highlight(name) else PALE_BLUE for name in names]
    ax.barh(names, values, color=colors, height=0.6)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", colors=INK)
    for row, (value, label) in enumerate(zip(values, labels, strict=True)):
        ax.annotate(
            label,
            (value, row),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=INK,
        )
    ax.margins(x=0.22)


def model_comparison(metrics: dict, path: Path) -> None:
    scores = {n: m["cross_validation"] for n, m in metrics["models"].items()}
    names = sorted(scores, key=lambda n: -scores[n]["pr_auc"])
    figure, ax = _axes("PR-AUC in 5-fold cross-validation (a random guess scores 0.22)", 3.4)
    _bars(
        ax,
        names,
        [scores[n]["pr_auc"] for n in names],
        [f"{scores[n]['pr_auc']:.3f} ± {scores[n]['pr_auc_std']:.3f}" for n in names],
        lambda n: n == metrics["chosen_model"],
    )
    _save(figure, path)


def band_rates(metrics: dict, path: Path) -> None:
    bands = metrics["bands"]
    figure, ax = _axes("How many applicants in each band really defaulted (test set)", 2.4)
    _bars(
        ax,
        [b["band"] for b in bands],
        [b["default_rate"] for b in bands],
        [f"{b['default_rate']:.1%} of {b['applicants']:,} applicants" for b in bands],
    )
    ax.margins(x=0.35)
    _save(figure, path)


def feature_importance(metrics: dict, path: Path) -> None:
    rows = [r for r in metrics["importance"] if r["auc_drop"] >= 0.0005]
    figure, ax = _axes("ROC-AUC lost when one input is shuffled (test set)", 3.8)
    _bars(
        ax,
        [LABELS[r["column"]] for r in rows],
        [r["auc_drop"] for r in rows],
        [f"{r['auc_drop']:.3f}" for r in rows],
    )
    _save(figure, path)


def precision_recall(y_test, probabilities, path: Path) -> None:
    precision, recall, thresholds = precision_recall_curve(y_test, probabilities)
    figure, ax = _axes("Catching more defaults costs more false alarms (test set)", 4.2)
    ax.plot(recall, precision, color=BLUE, linewidth=2)
    ax.grid(color=GRID, linewidth=0.8)
    for threshold, name in ((0.5, "High band starts (50%)"), (0.2, "Medium band starts (20%)")):
        i = int((thresholds < threshold).sum())
        ax.plot(recall[i], precision[i], "o", color=BLUE, markersize=8, markeredgecolor="white")
        ax.annotate(
            f"{name}\nprecision {precision[i]:.0%}, recall {recall[i]:.0%}",
            (recall[i], precision[i]),
            xytext=(-10, -14),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=9.5,
            color=INK,
        )
    ax.set_xlabel("Recall: share of real defaults caught", color=MUTED, fontsize=9.5)
    ax.set_ylabel("Precision", color=MUTED, fontsize=9.5)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.04)
    _save(figure, path)


def save_all(metrics: dict, y_test, probabilities, folder: Path) -> None:
    model_comparison(metrics, folder / "model_comparison.png")
    band_rates(metrics, folder / "risk_bands.png")
    feature_importance(metrics, folder / "feature_importance.png")
    precision_recall(y_test, probabilities, folder / "precision_recall.png")
