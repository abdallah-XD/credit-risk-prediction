"""Turn raw loan applications into the 19 numeric features the models use."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

GRADES = ["A", "B", "C", "D", "E", "F", "G"]
HOME_OWNERSHIP = ["MORTGAGE", "OTHER", "OWN", "RENT"]
LOAN_INTENTS = [
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
]

RAW_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]
CAPPED_COLUMNS = ["person_income", "loan_amnt", "loan_percent_income", "person_emp_length"]

LABELS = {
    "person_age": "Age",
    "person_income": "Income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Years employed",
    "loan_intent": "Loan purpose",
    "loan_grade": "Loan grade (set by lender)",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate (set by lender)",
    "loan_percent_income": "Loan as share of income",
    "cb_person_default_on_file": "Earlier default on file",
    "cb_person_cred_hist_length": "Credit history length",
}


def source_column(feature: str) -> str:
    """The raw column a model feature was built from."""
    if feature.startswith("home_"):
        return "person_home_ownership"
    if feature.startswith("intent_"):
        return "loan_intent"
    return {
        "cred_hist_to_age_ratio": "cb_person_cred_hist_length",
        "emp_to_age_ratio": "person_emp_length",
        "person_income_log": "person_income",
        "loan_amnt_log": "loan_amnt",
        "default_on_file": "cb_person_default_on_file",
    }.get(feature, feature)


class CreditFeatures(BaseEstimator, TransformerMixin):
    """Cap outliers, fill gaps, add ratios and logs, and encode categories.

    `fit` learns the caps and medians from the rows it is given and nothing else. Used
    inside a Pipeline, that means the test set and the validation folds never leak into
    them, and a new application gets exactly the treatment the training rows got.

    Set `use_lender_pricing=False` to leave out the grade and interest rate, which the
    lender sets after a first assessment of the applicant.
    """

    def __init__(self, use_lender_pricing: bool = True):
        self.use_lender_pricing = use_lender_pricing

    def fit(self, X: pd.DataFrame, y=None):
        q1 = X[CAPPED_COLUMNS].quantile(0.25)
        q3 = X[CAPPED_COLUMNS].quantile(0.75)
        self.upper_caps_ = (q3 + 1.5 * (q3 - q1)).to_dict()
        self.rate_by_grade_ = X.groupby("loan_grade")["loan_int_rate"].median().to_dict()
        self.rate_overall_ = float(X["loan_int_rate"].median())
        self.employment_median_ = float(X["person_emp_length"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "upper_caps_")
        raw = X[RAW_COLUMNS].copy()
        for column, cap in self.upper_caps_.items():
            raw[column] = raw[column].clip(lower=0, upper=cap)

        rate = (
            raw["loan_int_rate"]
            .fillna(raw["loan_grade"].map(self.rate_by_grade_))
            .fillna(self.rate_overall_)
        )
        employment = raw["person_emp_length"].fillna(self.employment_median_)

        out = pd.DataFrame(index=raw.index)
        out["person_age"] = raw["person_age"]
        out["person_emp_length"] = employment
        out["loan_percent_income"] = raw["loan_percent_income"]
        out["cb_person_cred_hist_length"] = raw["cb_person_cred_hist_length"]
        out["cred_hist_to_age_ratio"] = raw["cb_person_cred_hist_length"] / raw["person_age"]
        out["emp_to_age_ratio"] = employment / raw["person_age"]
        out["person_income_log"] = np.log1p(raw["person_income"])
        out["loan_amnt_log"] = np.log1p(raw["loan_amnt"])
        out["default_on_file"] = raw["cb_person_default_on_file"] == "Y"
        # The first value of each list is the baseline, so it gets no column of its own.
        for value in HOME_OWNERSHIP[1:]:
            out[f"home_{value.lower()}"] = raw["person_home_ownership"] == value
        for value in LOAN_INTENTS[1:]:
            out[f"intent_{value.lower()}"] = raw["loan_intent"] == value
        if self.use_lender_pricing:
            out["loan_int_rate"] = rate
            out["loan_grade"] = raw["loan_grade"].map({g: i for i, g in enumerate(GRADES)})
        return out.astype(float)
