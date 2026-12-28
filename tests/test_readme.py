"""The README quotes results by hand, so check them against the saved metrics."""

import json

import pytest

from credit_risk.data import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", METRICS["models"])
def test_model_row_matches_the_saved_metrics(name):
    cv, test = METRICS["models"][name]["cross_validation"], METRICS["models"][name]["test"]
    shown = f"**{name}**" if name == METRICS["chosen_model"] else name
    row = (
        f"| {shown} | {cv['roc_auc']:.3f} ± {cv['roc_auc_std']:.3f} "
        f"| {cv['pr_auc']:.3f} ± {cv['pr_auc_std']:.3f} | {test['roc_auc']:.3f} "
        f"| {test['precision']:.1%} | {test['recall']:.1%} |"
    )
    assert row in README


def test_other_quoted_numbers():
    without = METRICS["without_lender_pricing"]["test"]
    caught = 1 - METRICS["bands"][0]["share_of_all_defaults"]
    text = " ".join(README.split())
    assert f"ROC-AUC of {without['roc_auc']:.3f} and catches {without['recall']:.1%}" in text
    assert f"brings the share caught to {caught:.0%}" in text
    assert f"{METRICS['rows']['default_rate']:.1%} of them defaulted" in text
    assert f"On {METRICS['rows']['test']:,} loans" in text
