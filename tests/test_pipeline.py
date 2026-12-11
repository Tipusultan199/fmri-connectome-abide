"""End-to-end run on synthetic data: every stage, every output file, and the README update."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from abide_connectome.cli import main
from abide_connectome.pipeline import run_pipeline
from abide_connectome.reporting import README_END, README_START
from abide_connectome.utils import read_json

FIGURES = ["benchmark", "baselines", "loso_sites", "roc", "permutation", "top_rois",
           "connectome"]
TABLES = ["qc", "demographics", "sites", "benchmark_summary", "baselines_summary",
          "loso_per_site", "robustness_summary", "top_edges", "top_rois"]


def test_end_to_end_synthetic(fast_config, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# Demo\n\n{README_START}\nold text\n{README_END}\n\nFooter\n",
                      encoding="utf-8")
    paths = run_pipeline(fast_config, readme=readme)

    summary = pd.read_csv(paths.tables / "benchmark_summary.csv")
    assert len(summary) == 2 * 2 * 2  # measures x classifiers x schemes
    best = read_json(paths.best)
    assert set(best) >= {"atlas", "kind", "classifier", "params", "selected_on"}
    row = summary[(summary["kind"] == best["kind"]) & (summary["classifier"] == best["classifier"])
                  & (summary["scheme"] == "stratified")].iloc[0]
    assert row["balanced_accuracy_mean"] > 0.6  # the planted group effect is found

    baselines = pd.read_csv(paths.tables / "baselines_summary.csv")
    chance = baselines[(baselines["classifier"] == "Chance (majority class)")
                       & (baselines["scheme"] == "stratified")].iloc[0]
    assert chance["balanced_accuracy_mean"] == pytest.approx(0.5)

    perm = read_json(paths.raw / "permutation.json")
    assert perm["n_permutations"] == 19 and perm["p_value"] <= 0.1

    for name in FIGURES:
        assert (paths.figures / f"{name}.png").stat().st_size > 5_000, name
    for name in TABLES:
        assert (paths.tables / f"{name}.csv").exists(), name
        assert (paths.tables / f"{name}.md").exists(), name
    results = (paths.root / "RESULTS.md").read_text(encoding="utf-8")
    assert "## Headline" in results and "figures/benchmark.png" in results
    assert "n/a" not in results  # every pipeline has stratified and leave-one-site-out results
    assert json.loads((paths.root / "run_info.json").read_text())["n_subjects"] == 118

    text = readme.read_text(encoding="utf-8")
    assert "old text" not in text and text.endswith("Footer\n")
    assert "(results/smoke/RESULTS.md)" in text

    # the report can be rebuilt from saved results without refitting anything
    (paths.figures / "benchmark.png").unlink()
    run_pipeline(fast_config, stages=["report"])
    assert (paths.figures / "benchmark.png").exists()


def test_cli_info_and_prepare(capsys, configs_dir):
    assert main(["info"]) == 0
    assert "numpy" in json.loads(capsys.readouterr().out)
    assert main(["prepare", "--config", str(configs_dir / "smoke.yaml")]) == 0
    assert "nothing to download" in capsys.readouterr().out


def test_later_stage_without_benchmark_fails_clearly(fast_config):
    with pytest.raises(FileNotFoundError, match="benchmark"):
        run_pipeline(fast_config, stages=["interpret"])
