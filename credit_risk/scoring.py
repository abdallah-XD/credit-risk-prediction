"""Score one loan application with the trained model and say what moved the result."""

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from pydantic import BaseModel, ConfigDict, Field
from xgboost import DMatrix

from credit_risk.data import MAX_AGE, MAX_EMPLOYMENT_YEARS, ROOT
from credit_risk.features import LABELS, RAW_COLUMNS, source_column

MODEL_PATH = ROOT / "models" / "credit_risk_model.joblib"

# (name, probability where the band ends)
BANDS = [("Low", 0.20), ("Medium", 0.50), ("High", 1.01)]


class LoanApplication(BaseModel):
    """One applicant. A missing rate or employment length is filled as it was in training."""

    model_config = ConfigDict(extra="forbid")

    person_age: int = Field(ge=18, le=MAX_AGE)
    person_income: float = Field(gt=0)
    person_home_ownership: Literal["MORTGAGE", "OTHER", "OWN", "RENT"]
    person_emp_length: float | None = Field(default=None, ge=0, le=MAX_EMPLOYMENT_YEARS)
    loan_intent: Literal[
        "DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float | None = Field(default=None, ge=0, le=100)
    cb_person_default_on_file: Literal["N", "Y"]
    cb_person_cred_hist_length: int = Field(ge=0, le=MAX_AGE)

    def to_frame(self) -> pd.DataFrame:
        row = self.model_dump()
        row["loan_percent_income"] = round(self.loan_amnt / self.person_income, 2)
        frame = pd.DataFrame([row])[RAW_COLUMNS]
        return frame.astype({"person_emp_length": float, "loan_int_rate": float})


class Reason(BaseModel):
    column: str
    label: str
    effect: float = Field(description="Change in log-odds. Above zero raises the risk.")


class Assessment(BaseModel):
    probability: float
    band: Literal["Low", "Medium", "High"]
    loan_percent_income: float
    reasons: list[Reason]


def risk_band(probability: float) -> str:
    return next(name for name, end in BANDS if probability < end)


def load_model(path: Path = MODEL_PATH):
    """Load the saved pipeline. Only open model files you trust: joblib can run code."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m credit_risk.train")
    return joblib.load(path)


def explain(model, frame: pd.DataFrame) -> list[Reason]:
    """Exact SHAP values of the tree model, added up per raw column, strongest first."""
    features = model[:-1].transform(frame)
    classifier = model[-1]
    if isinstance(classifier, LGBMClassifier):
        values = classifier.predict(features, pred_contrib=True)[0]
    else:
        values = classifier.get_booster().predict(DMatrix(features), pred_contribs=True)[0]
    # The last value is the starting point that is the same for everybody.
    effects = pd.Series(values[:-1], index=features.columns).groupby(source_column).sum()
    return [
        Reason(column=column, label=LABELS[column], effect=round(float(effect), 4))
        for column, effect in effects.sort_values(key=abs, ascending=False).items()
    ]


def assess(application: LoanApplication, model) -> Assessment:
    frame = application.to_frame()
    probability = float(model.predict_proba(frame)[0, 1])
    return Assessment(
        probability=round(probability, 4),
        band=risk_band(probability),
        loan_percent_income=float(frame["loan_percent_income"].iloc[0]),
        reasons=explain(model, frame),
    )
