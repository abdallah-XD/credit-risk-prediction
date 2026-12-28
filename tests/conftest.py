import pytest

from credit_risk import models
from credit_risk.data import load_loans, split


@pytest.fixture(scope="session")
def parts():
    return split(load_loans())


@pytest.fixture(scope="session")
def model(parts):
    """A quick model on part of the training rows, so the tests never need the saved one."""
    X_train, _, y_train, _ = parts
    return models.xgboost().fit(X_train[:8000], y_train[:8000])


@pytest.fixture
def application():
    return {
        "person_age": 30,
        "person_income": 60000,
        "person_home_ownership": "RENT",
        "person_emp_length": 4,
        "loan_intent": "EDUCATION",
        "loan_grade": "B",
        "loan_amnt": 6000,
        "loan_int_rate": 11.0,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 5,
    }
