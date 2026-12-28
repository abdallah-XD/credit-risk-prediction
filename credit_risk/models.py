"""The six models that are compared, each behind the same feature step."""

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from credit_risk.data import SEED
from credit_risk.features import CreditFeatures

THREADS = 2


def _pipeline(classifier, scale: bool = False, use_lender_pricing: bool = True) -> Pipeline:
    steps = [("features", CreditFeatures(use_lender_pricing=use_lender_pricing))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def xgboost(use_lender_pricing: bool = True) -> Pipeline:
    return _pipeline(
        XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=SEED,
            eval_metric="logloss",
            n_jobs=THREADS,
        ),
        use_lender_pricing=use_lender_pricing,
    )


def lightgbm() -> Pipeline:
    return _pipeline(
        LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=SEED,
            n_jobs=THREADS,
            verbose=-1,
        )
    )


def all_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": _pipeline(
            LogisticRegression(max_iter=1000, random_state=SEED), scale=True
        ),
        "Decision Tree": _pipeline(DecisionTreeClassifier(max_depth=6, random_state=SEED)),
        "Random Forest": _pipeline(
            RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=SEED, n_jobs=THREADS
            )
        ),
        "SVM (RBF)": _pipeline(SVC(kernel="rbf", cache_size=500), scale=True),
        "XGBoost": xgboost(),
        "LightGBM": lightgbm(),
    }
