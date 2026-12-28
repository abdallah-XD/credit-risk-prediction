import math

import pytest
from pydantic import ValidationError

from credit_risk.scoring import LoanApplication, assess, load_model, risk_band


@pytest.mark.parametrize(
    ("probability", "band"),
    [(0, "Low"), (0.1999, "Low"), (0.2, "Medium"), (0.4999, "Medium"), (0.5, "High"), (1, "High")],
)
def test_band_edges(probability, band):
    assert risk_band(probability) == band


def test_a_bigger_loan_on_the_same_income_is_riskier(application, model):
    small = assess(LoanApplication(**application), model)
    large = assess(LoanApplication(**{**application, "loan_amnt": 30000}), model)
    assert large.loan_percent_income == 0.5
    assert large.probability > small.probability


def test_reasons_add_up_to_the_estimate(application, model):
    """SHAP values plus the shared starting point must give back the model's own answer."""
    first = assess(LoanApplication(**application), model)
    second = assess(
        LoanApplication(**{**application, "loan_grade": "F", "loan_amnt": 20000}), model
    )
    change = sum(r.effect for r in second.reasons) - sum(r.effect for r in first.reasons)
    log_odds = [math.log(a.probability / (1 - a.probability)) for a in (first, second)]
    assert change == pytest.approx(log_odds[1] - log_odds[0], abs=0.02)


def test_gaps_are_allowed_where_training_had_gaps(application, model):
    del application["person_emp_length"], application["loan_int_rate"]
    assert 0 <= assess(LoanApplication(**application), model).probability <= 1


@pytest.mark.parametrize(
    "wrong",
    [{"person_age": 12}, {"person_income": 0}, {"loan_grade": "Z"}, {"loan_status": 1}],
)
def test_bad_applications_are_refused(application, wrong):
    with pytest.raises(ValidationError):
        LoanApplication(**{**application, **wrong})


def test_missing_model_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="credit_risk.train"):
        load_model(tmp_path / "none.joblib")
