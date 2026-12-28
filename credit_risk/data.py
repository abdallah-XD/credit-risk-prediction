"""Load the raw loans, remove broken rows and split them."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "credit_risk_dataset.csv"

TARGET = "loan_status"
SEED = 42
TEST_SIZE = 0.2

# Above these values a row is a typing mistake, not an unusual person.
MAX_AGE = 100
MAX_EMPLOYMENT_YEARS = 60


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated rows and impossible ages or employment lengths.

    These are fixed rules, so they are safe to apply before the split. Anything that
    has to be learned from the data (caps, medians) lives in `features.py`.
    """
    loans = raw.drop_duplicates()
    employment = loans["person_emp_length"]
    possible = (loans["person_age"] <= MAX_AGE) & (
        employment.isna() | (employment <= MAX_EMPLOYMENT_YEARS)
    )
    return loans[possible].reset_index(drop=True)


def load_loans(path: Path = DATA_PATH) -> pd.DataFrame:
    return clean(pd.read_csv(path))


def split(loans: pd.DataFrame):
    """Return X_train, X_test, y_train, y_test with the same default rate in both parts."""
    return train_test_split(
        loans.drop(columns=TARGET),
        loans[TARGET],
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=loans[TARGET],
    )
