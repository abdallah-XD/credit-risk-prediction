import pandas as pd

from credit_risk.data import DATA_PATH, clean


def test_clean_removes_repeats_and_impossible_people():
    raw = pd.DataFrame(
        {"person_age": [30, 30, 144, 40, 25], "person_emp_length": [5, 5, 4, 123, None]}
    )
    assert clean(raw)["person_age"].tolist() == [30, 25]


def test_row_counts_quoted_in_the_readme():
    raw = pd.read_csv(DATA_PATH)
    assert len(raw) == 32581
    assert len(clean(raw)) == 32409


def test_split_keeps_the_default_rate_and_shares_no_row(parts):
    X_train, X_test, y_train, y_test = parts
    assert abs(y_train.mean() - y_test.mean()) < 0.001
    assert not set(X_train.index) & set(X_test.index)
    assert "loan_status" not in X_train
