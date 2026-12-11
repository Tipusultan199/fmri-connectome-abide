from __future__ import annotations

import numpy as np
import pandas as pd

from abide_connectome.reporting import (
    README_END,
    README_START,
    fmt_ci,
    fmt_p,
    headline,
    leaderboard,
    markdown_table,
    update_readme,
)


def _summary():
    rows = []
    for classifier, strat, loso in (("ridge", 0.70, 0.66), ("logistic_l2", 0.72, 0.64)):
        for scheme, value in (("stratified", strat), ("loso", loso)):
            rows.append({"atlas": "aal", "kind": "tangent", "classifier": classifier,
                         "scheme": scheme, "balanced_accuracy_mean": value,
                         "balanced_accuracy_ci_low": value - 0.05,
                         "balanced_accuracy_ci_high": value + 0.05, "roc_auc_mean": value + 0.03})
    return pd.DataFrame(rows)


def test_leaderboard_has_both_schemes_sorted_by_stratified_accuracy():
    board = leaderboard(_summary())
    assert board["pipeline"].tolist() == ["AAL (116 regions) · Tangent · Logistic (L2)",
                                          "AAL (116 regions) · Tangent · Ridge"]
    assert board["Stratified balanced accuracy [95% CI]"].tolist() == [
        "0.720 [0.670, 0.770]", "0.700 [0.650, 0.750]"]
    assert board["LOSO balanced accuracy [95% CI]"].tolist() == [
        "0.640 [0.590, 0.690]", "0.660 [0.610, 0.710]"]
    assert board["LOSO AUC"].tolist() == ["0.670", "0.690"]


def test_markdown_table_formats_missing_values_and_pipes():
    frame = pd.DataFrame({"name": ["a|b", "c"], "value": [0.12345, np.nan],
                          "count": pd.array([3, None], dtype="Int64")})
    lines = markdown_table(frame).splitlines()
    assert lines[0] == "| name | value | count |"
    assert lines[2] == "| a\\|b | 0.123 | 3 |"
    assert lines[3] == "| c |  |  |"


def test_markdown_table_column_formatters():
    frame = pd.DataFrame({"measure": ["age", "sex"], "p": [0.0004, 0.0312]})
    lines = markdown_table(frame, formatters={"p": fmt_p}).splitlines()
    assert lines[2:] == ["| age | < 0.001 |", "| sex | 0.031 |"]


def test_fmt_p():
    assert fmt_p(0.0004) == "< 0.001"
    assert fmt_p(0.001) == "0.001"
    assert fmt_p(0.0312) == "0.031"
    assert fmt_p(np.nan) == ""


def test_headline_marks_a_permutation_p_value_at_its_floor():
    summary = _summary().assign(accuracy_mean=0.7, sensitivity_mean=0.6, specificity_mean=0.8)
    best = {"atlas": "aal", "kind": "tangent", "classifier": "ridge",
            "selected_on": "highest mean balanced accuracy under stratified k-fold CV"}
    perm = {"n_permutations": 1000, "within_site": True, "scheme": "first repeat",
            "observed_balanced_accuracy": 0.70, "null_mean": 0.51, "p_value": 1 / 1001}
    ctx = {"summary": summary, "best": best, "data_description": "ABIDE", "permutation": perm}
    line = headline(ctx)[-1]
    assert line.endswith("p = 0.001 (the smallest possible with 1000 permutations)")
    perm["p_value"] = 3 / 1001
    assert headline(ctx)[-1].endswith("p = 0.003")


def test_fmt_ci():
    assert fmt_ci(0.7, 0.65, 0.75) == "0.700 [0.650, 0.750]"
    assert fmt_ci(0.7, np.nan, np.nan) == "0.700"
    assert fmt_ci(np.nan, 0.1, 0.2) == "n/a"


def test_update_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{README_START}\nold\n{README_END}\noutro\n", encoding="utf-8")
    block = f"{README_START}\nnew\n{README_END}"
    assert update_readme(readme, block)
    assert readme.read_text(encoding="utf-8") == f"intro\n{block}\noutro\n"
    readme.write_text("no markers here\n", encoding="utf-8")
    assert not update_readme(readme, "x")
