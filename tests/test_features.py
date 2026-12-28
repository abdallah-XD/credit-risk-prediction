import numpy as np
import pytest

from credit_risk.features import LABELS, CreditFeatures, source_column


def test_nineteen_numeric_features_without_gaps(parts):
    X_train, X_test, *_ = parts
    out = CreditFeatures().fit(X_train).transform(X_test)
    assert out.shape == (len(X_test), 19)
    assert not out.isna().any().any()
    assert {source_column(name) for name in out} == set(LABELS)


def test_nothing_is_learned_from_the_rows_being_transformed(parts):
    X_train, X_test, *_ = parts
    features = CreditFeatures().fit(X_train)
    alone = features.transform(X_test.iloc[[0]])
    strange = X_test.copy()
    strange.iloc[1:, strange.columns.get_loc("person_income")] = 10**9
    assert np.allclose(alone, features.transform(strange).iloc[[0]])


def test_missing_rate_takes_the_usual_rate_of_its_grade(parts):
    X_train, *_ = parts
    features = CreditFeatures().fit(X_train)
    row = X_train[X_train["loan_grade"] == "D"].iloc[[0]].assign(loan_int_rate=np.nan)
    expected = X_train.loc[X_train["loan_grade"] == "D", "loan_int_rate"].median()
    assert features.transform(row)["loan_int_rate"].item() == pytest.approx(expected)


def test_lender_pricing_can_be_left_out(parts):
    X_train, *_ = parts
    out = CreditFeatures(use_lender_pricing=False).fit_transform(X_train)
    assert not {"loan_grade", "loan_int_rate"} & set(out)
