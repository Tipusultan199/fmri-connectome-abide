"""End-to-end orchestration. Every stage writes its outputs, so a run can be resumed by stage."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from abide_connectome import __version__, plotting
from abide_connectome.atlases import AtlasInfo, atlas_info
from abide_connectome.config import STAGES, RunConfig
from abide_connectome.data import Dataset, load_dataset
from abide_connectome.evaluation import (
    make_splits,
    mean_roc,
    modal_params,
    per_site_table,
    run_baselines,
    run_benchmark,
    run_permutation_test,
    run_robustness,
    select_best,
    splits_to_records,
    stratified_summary,
    summarize,
)
from abide_connectome.interpret import interpret
from abide_connectome.reporting import (
    PER_SITE_COLUMNS,
    baselines_table,
    demographics_table,
    fmt_ci,
    fmt_p,
    leaderboard,
    pipeline_name,
    readme_block,
    results_markdown,
    site_table,
    timestamp,
    update_readme,
    write_table,
)
from abide_connectome.utils import (
    environment_info,
    get_logger,
    read_json,
    resolve_n_jobs,
    setup_logging,
    timed,
    write_json,
)

PIPELINES = {"cpac": "C-PAC", "css": "CCS", "dparsf": "DPARSF", "niak": "NIAK"}
VARIANT_LABELS = {
    "none": "As in the benchmark",
    "deconfound": "Age, sex and motion regressed out",
    "combat": "ComBat site harmonisation",
}


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def best(self) -> Path:
        return self.raw / "best_pipeline.json"

    def make(self) -> None:
        for folder in (self.raw, self.tables, self.figures):
            folder.mkdir(parents=True, exist_ok=True)


def describe_data(cfg: RunConfig, ds: Dataset) -> str:
    n, n_asd = ds.n_subjects, int(ds.y.sum())
    n_sites = len(set(ds.institutions))
    if ds.source == "synthetic":
        return (f"synthetic multi-site data: {n} subjects ({n_asd} 'autism', {n - n_asd} "
                f"'control') from {n_sites} sites. This checks the pipeline; it is not a result.")
    filt = "band-pass filtered" if cfg.data.band_pass_filtering else "no band-pass filter"
    gsr = "global signal regression" if cfg.data.global_signal_regression else "no GSR"
    return (f"ABIDE I Preprocessed ({PIPELINES.get(cfg.data.pipeline, cfg.data.pipeline)}, "
            f"{filt}, {gsr}, quality-checked): {n} subjects ({n_asd} autism, {n - n_asd} "
            f"control) from {n_sites} sites after QC")


def _best_mask(frame: pd.DataFrame, best: dict[str, Any]) -> np.ndarray:
    mask = np.ones(len(frame), dtype=bool)
    for key in ("atlas", "kind", "classifier"):
        mask &= frame[key].to_numpy() == best[key]
    return mask


def _load_best(paths: RunPaths) -> dict[str, Any]:
    if not paths.best.exists():
        raise FileNotFoundError(f"{paths.best} is missing: run the 'benchmark' stage first.")
    return read_json(paths.best)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


# ----------------------------------------------------------------------------- stages


def _stage_benchmark(ds: Dataset, splits: list, cfg: RunConfig, n_jobs: int,
                     paths: RunPaths) -> None:
    folds, preds = run_benchmark(ds, splits, cfg, n_jobs)
    folds.to_csv(paths.raw / "benchmark_folds.csv", index=False)
    preds.to_csv(paths.raw / "benchmark_predictions.csv.gz", index=False)
    summary = summarize(folds, preds, cfg.cv.n_bootstrap, cfg.seed)
    write_table(summary, paths.tables / "benchmark_summary.csv")
    best = select_best(summary)
    stratified = folds[folds["scheme"] == "stratified"]
    best["params"] = modal_params(stratified if not stratified.empty else folds, best)
    write_json(paths.best, best)
    get_logger().info("Best pipeline: %s, hyper-parameters %s", pipeline_name(best),
                      best["params"])


def _stage_baselines(ds: Dataset, splits: list, cfg: RunConfig, paths: RunPaths) -> None:
    with timed("Nuisance-only baselines"):
        folds, preds = run_baselines(ds, splits)
    folds.to_csv(paths.raw / "baselines_folds.csv", index=False)
    preds.to_csv(paths.raw / "baselines_predictions.csv.gz", index=False)
    summary = summarize(folds, preds, cfg.cv.n_bootstrap, cfg.seed)
    write_table(summary, paths.tables / "baselines_summary.csv")


def _stage_permutation(ds: Dataset, splits: list, cfg: RunConfig, n_jobs: int,
                       paths: RunPaths) -> None:
    best = _load_best(paths)
    result, null = run_permutation_test(ds, best, best["params"], splits, cfg, n_jobs, paths.raw)
    write_json(paths.raw / "permutation.json", result)
    pd.DataFrame({"balanced_accuracy": null}).to_csv(paths.raw / "permutation_null.csv",
                                                     index=False)
    get_logger().info("Permutation test: observed %.3f, null mean %.3f, p = %.4f",
                      result["observed_balanced_accuracy"], result["null_mean"],
                      result["p_value"])


def _stage_robustness(ds: Dataset, splits: list, cfg: RunConfig, n_jobs: int,
                      paths: RunPaths) -> None:
    best = _load_best(paths)
    folds = run_robustness(ds, best, splits, cfg, n_jobs)
    if folds.empty:
        return
    folds.to_csv(paths.raw / "robustness_folds.csv", index=False)
    rows = [{"variant": variant, **stratified_summary(group)}
            for variant, group in folds.groupby("variant", sort=False)]
    write_table(pd.DataFrame(rows), paths.tables / "robustness_summary.csv")


def atlas_info_for(ds: Dataset, atlas: str, data_dir: str) -> AtlasInfo:
    labels = ds.roi_labels[atlas]
    if ds.source == "synthetic":
        return AtlasInfo(labels, [f"{atlas} region {lab}" for lab in labels],
                         ds.coords.get(atlas))
    return atlas_info(atlas, data_dir, labels)


def _stage_interpret(ds: Dataset, cfg: RunConfig, paths: RunPaths) -> None:
    best = _load_best(paths)
    info = atlas_info_for(ds, best["atlas"], cfg.data.data_dir)
    with timed("Interpretation: refit the best pipeline on all subjects"):
        result = interpret(ds, best, best["params"], cfg, info)
    result.edges.head(1000).to_csv(paths.raw / "interpret_edges.csv", index=False)
    result.rois.to_csv(paths.raw / "interpret_rois.csv", index=False)
    edge_cols = ["rank", "name_a", "name_b", "weight", "cohens_d", "mean_autism",
                 "mean_control"]
    write_table(result.edges.head(cfg.interpret.top_k_edges)[edge_cols],
                paths.tables / "top_edges.csv")
    roi_cols = [c for c in ("rank", "name", "label", "strength", "x", "y", "z")
                if c in result.rois.columns]
    write_table(result.rois.head(cfg.interpret.top_k_rois)[roi_cols],
                paths.tables / "top_rois.csv")


def _stage_report(ds: Dataset, qc: pd.DataFrame, cfg: RunConfig, paths: RunPaths,
                  readme: Path | None) -> None:
    logger = get_logger()
    summary = pd.read_csv(paths.tables / "benchmark_summary.csv")
    best = _load_best(paths)
    figures: dict[str, str] = {}

    def keep(key: str, path: Path | None) -> None:
        if path is not None:
            figures[key] = path.relative_to(paths.root).as_posix()

    ctx: dict[str, Any] = {
        "name": cfg.name, "version": __version__, "timestamp": timestamp(), "best": best,
        "summary": summary, "data_description": describe_data(cfg, ds), "figures": figures,
        "leaderboard": leaderboard(summary), "qc": qc,
        "demographics": demographics_table(ds.phenotypes),
        "n_stratified_folds": cfg.cv.n_splits * cfg.cv.n_repeats,
        "environment": pd.DataFrame(list(environment_info().items()),
                                    columns=["package", "version"]),
    }
    with timed("Figures and report"):
        keep("benchmark", plotting.plot_benchmark(summary, paths.figures / "benchmark.png"))
        base_path = paths.tables / "baselines_summary.csv"
        if base_path.exists():
            baselines = pd.read_csv(base_path)
            ctx["baselines"] = baselines
            ctx["baselines_table"] = baselines_table(baselines)
            keep("baselines", plotting.plot_baselines(baselines, summary[_best_mask(summary, best)],
                                                      paths.figures / "baselines.png"))
        preds = pd.read_csv(paths.raw / "benchmark_predictions.csv.gz")
        best_preds = preds[_best_mask(preds, best)]
        loso = best_preds[best_preds["scheme"] == "loso"]
        if not loso.empty:
            per_site = per_site_table(loso)
            write_table(per_site.rename(columns=PER_SITE_COLUMNS),
                        paths.tables / "loso_per_site.csv")
            ctx["per_site"] = per_site.rename(columns=PER_SITE_COLUMNS)
            pooled = summary[_best_mask(summary, best) & (summary["scheme"] == "loso").to_numpy()]
            keep("loso_sites", plotting.plot_loso_sites(
                per_site, float(pooled["balanced_accuracy_mean"].iloc[0]),
                paths.figures / "loso_sites.png"))
        curves = {scheme: mean_roc(best_preds[best_preds["scheme"] == scheme])
                  for scheme in ("stratified", "loso")
                  if (best_preds["scheme"] == scheme).any()}
        if curves:
            keep("roc", plotting.plot_roc(curves, paths.figures / "roc.png"))
        if (paths.raw / "permutation.json").exists():
            perm = read_json(paths.raw / "permutation.json")
            null = pd.read_csv(paths.raw / "permutation_null.csv")["balanced_accuracy"].to_numpy()
            ctx["permutation"] = perm
            keep("permutation", plotting.plot_permutation(
                null, perm["observed_balanced_accuracy"], perm["p_value"],
                paths.figures / "permutation.png", within_site=perm["within_site"]))
        robustness_path = paths.tables / "robustness_summary.csv"
        if robustness_path.exists():
            rob = pd.read_csv(robustness_path)
            ctx["robustness"] = pd.DataFrame({
                "variant": [VARIANT_LABELS.get(v, v) for v in rob["variant"]],
                "balanced accuracy [95% CI]": [
                    fmt_ci(m, lo, hi) for m, lo, hi in zip(
                        rob["balanced_accuracy_mean"], rob["balanced_accuracy_ci_low"],
                        rob["balanced_accuracy_ci_high"], strict=True)],
                "AUC": rob["roc_auc_mean"].round(3),
                "folds": rob["n_folds"],
            })
        if (paths.raw / "interpret_edges.csv").exists():
            edges = pd.read_csv(paths.raw / "interpret_edges.csv")
            rois = pd.read_csv(paths.raw / "interpret_rois.csv")
            keep("top_rois", plotting.plot_top_rois(rois, cfg.interpret.top_k_rois,
                                                    paths.figures / "top_rois.png"))
            if {"x", "y", "z"} <= set(rois.columns):
                coords = np.full((len(rois), 3), np.nan)
                coords[rois["roi"].to_numpy(dtype=int)] = rois[["x", "y", "z"]].to_numpy(float)
                title = f"Top {cfg.interpret.top_k_edges} connections, {pipeline_name(best)}"
                keep("glass_brain", plotting.plot_glass_brain(
                    edges, coords, cfg.interpret.top_k_edges,
                    paths.figures / "connectome.png", title))
            ctx["top_edges"] = edges.head(cfg.interpret.top_k_edges)[
                ["rank", "name_a", "name_b", "weight", "cohens_d"]
            ].rename(columns={"name_a": "region A", "name_b": "region B",
                              "weight": "pattern weight", "cohens_d": "Cohen's d"})

    (paths.root / "RESULTS.md").write_text(results_markdown(ctx), encoding="utf-8")
    write_json(paths.root / "run_info.json", {
        "name": cfg.name, "version": __version__, "report_generated": ctx["timestamp"],
        "git_commit": _git_commit(), "best_pipeline": best, "n_subjects": ds.n_subjects,
        "environment": environment_info(),
    })
    logger.info("Report written to %s", paths.root / "RESULTS.md")
    if readme is not None:
        if readme.exists() and update_readme(readme, readme_block(ctx, readme.parent.resolve(),
                                                                  paths.root.resolve())):
            logger.info("Updated the results section of %s", readme)
        else:
            logger.warning("Did not update %s (file or RESULTS markers missing)", readme)


# ----------------------------------------------------------------------------- entry point


def run_pipeline(cfg: RunConfig, stages: list[str] | None = None, n_jobs: int | None = None,
                 readme: Path | None = None) -> RunPaths:
    """Run the selected stages (default: all) and return the output folder layout."""
    selected = [s for s in STAGES if stages is None or s in stages]
    paths = RunPaths(cfg.run_dir)
    paths.make()
    logger = setup_logging(paths.root / "run.log")
    jobs = resolve_n_jobs(cfg.n_jobs if n_jobs is None else n_jobs)
    logger.info("abide-connectome %s | run '%s' | stages: %s | %d worker(s)", __version__,
                cfg.name, ", ".join(selected), jobs)
    write_json(paths.root / "config_used.json", cfg.to_dict())

    with timed("Loading data and quality control"):
        ds, qc = load_dataset(cfg.data)
    write_table(qc, paths.tables / "qc.csv")
    write_table(demographics_table(ds.phenotypes), paths.tables / "demographics.csv",
                formatters={"p": fmt_p})
    write_table(site_table(ds.phenotypes), paths.tables / "sites.csv")
    splits = make_splits(ds.phenotypes, cfg.cv, cfg.seed)
    write_json(paths.raw / "splits.json", splits_to_records(splits))

    if "benchmark" in selected:
        _stage_benchmark(ds, splits, cfg, jobs, paths)
    if "baselines" in selected and cfg.baselines.enabled:
        _stage_baselines(ds, splits, cfg, paths)
    if "permutation" in selected and cfg.permutation.enabled:
        _stage_permutation(ds, splits, cfg, jobs, paths)
    if "robustness" in selected and cfg.robustness.enabled and cfg.robustness.variants:
        _stage_robustness(ds, splits, cfg, jobs, paths)
    if "interpret" in selected and cfg.interpret.enabled:
        _stage_interpret(ds, cfg, paths)
    if "report" in selected:
        _stage_report(ds, qc, cfg, paths, readme)
    logger.info("Finished. Outputs are in %s", paths.root)
    return paths
