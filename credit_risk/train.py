"""Compare six models, train the chosen one and write every number the README quotes.

Run with: python -m credit_risk.train

Nothing is decided on the test set. The model is picked by 5-fold cross-validation on the
training rows, and the test set is read once at the end.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from credit_risk import models, plots
from credit_risk.data import ROOT, SEED, load_loans, split
from credit_risk.features import RAW_COLUMNS
from credit_risk.scoring import BANDS, MODEL_PATH, risk_band

REPORTS = ROOT / "reports"
FOLDS = 5
SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}


def cross_validated(pipeline, X, y) -> dict:
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_validate(pipeline, X, y, cv=folds, scoring=SCORING, n_jobs=2)
    result = {}
    for name in SCORING:
        values = scores[f"test_{name}"]
        result[name] = round(float(values.mean()), 4)
        result[f"{name}_std"] = round(float(values.std()), 4)
    return result


def ranking_scores(pipeline, X):
    """Probabilities when the model gives them, otherwise the distance from the boundary."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def on_test(pipeline, X, y) -> dict:
    scores, predicted = ranking_scores(pipeline, X), pipeline.predict(X)
    return {
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "accuracy": round(float((predicted == y).mean()), 4),
        "precision": round(float(precision_score(y, predicted)), 4),
        "recall": round(float(recall_score(y, predicted)), 4),
        "f1": round(float(f1_score(y, predicted)), 4),
    }


def band_table(probabilities, y) -> list[dict]:
    """How many applicants land in each band, and how many of them really defaulted."""
    frame = pd.DataFrame({"band": [risk_band(p) for p in probabilities], "default": y.to_numpy()})
    rows = []
    for name, _ in BANDS:
        part = frame[frame["band"] == name]["default"]
        rows.append(
            {
                "band": name,
                "applicants": int(part.size),
                "defaults": int(part.sum()),
                "default_rate": round(float(part.mean()), 4),
                "share_of_all_defaults": round(float(part.sum() / frame["default"].sum()), 4),
            }
        )
    return rows


def importance(pipeline, X, y) -> list[dict]:
    """How much ROC-AUC drops when one raw column is shuffled."""
    result = permutation_importance(
        pipeline, X[RAW_COLUMNS], y, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=2
    )
    order = result.importances_mean.argsort()[::-1]
    return [
        {"column": RAW_COLUMNS[i], "auc_drop": round(float(result.importances_mean[i]), 4)}
        for i in order
    ]


def main(reports: Path = REPORTS, model_path: Path = MODEL_PATH) -> dict:
    loans = load_loans()
    X_train, X_test, y_train, y_test = split(loans)

    comparison, fitted = {}, {}
    for name, pipeline in models.all_models().items():
        fitted[name] = pipeline.fit(X_train, y_train)
        comparison[name] = {
            "cross_validation": cross_validated(pipeline, X_train, y_train),
            "test": on_test(pipeline, X_test, y_test),
        }
        scores = comparison[name]["cross_validation"]
        print(f"{name:20} CV ROC-AUC {scores['roc_auc']:.4f}  recall {scores['recall']:.4f}")

    candidates = [name for name in comparison if hasattr(fitted[name], "predict_proba")]
    best = max(candidates, key=lambda n: comparison[n]["cross_validation"]["roc_auc"])
    model = fitted[best]
    probabilities = model.predict_proba(X_test)[:, 1]

    applicant_only = models.xgboost(use_lender_pricing=False).fit(X_train, y_train)
    metrics = {
        "rows": {
            "clean": len(loans),
            "train": len(X_train),
            "test": len(X_test),
            "default_rate": round(float(pd.concat([y_train, y_test]).mean()), 4),
        },
        "chosen_model": best,
        "models": comparison,
        "brier_score": round(float(brier_score_loss(y_test, probabilities)), 4),
        "bands": band_table(probabilities, y_test),
        "importance": importance(model, X_test, y_test),
        "without_lender_pricing": {
            "cross_validation": cross_validated(applicant_only, X_train, y_train),
            "test": on_test(applicant_only, X_test, y_test),
        },
    }

    (reports / "figures").mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    plots.save_all(metrics, y_test, probabilities, reports / "figures")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Chosen by cross-validation: {best}. Saved to {model_path.relative_to(ROOT)}")
    return metrics


if __name__ == "__main__":
    main()
