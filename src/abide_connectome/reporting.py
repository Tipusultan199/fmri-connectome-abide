"""Tables (CSV + Markdown twins), the RESULTS.md report and the README results block."""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from abide_connectome.atlases import ATLAS_TITLES
from abide_connectome.connectome import KIND_LABELS
from abide_connectome.evaluation import SCHEME_LABELS
from abide_connectome.models import CLASSIFIER_LABELS

PER_SITE_COLUMNS = {"n": "subjects", "n_autism": "autism",
                    "balanced_accuracy": "balanced accuracy", "roc_auc": "AUC"}

README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"


# ----------------------------------------------------------------------------- tables


def _cell(value: Any, floatfmt: str) -> str:
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else format(float(value), floatfmt)
    if value is None or value is pd.NA:
        return ""
    return str(value).replace("|", "\\|")


Formatters = dict[str, Callable[[Any], str]]


def markdown_table(df: pd.DataFrame, floatfmt: str = ".3f",
                   formatters: Formatters | None = None) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no extra dependency).

    ``formatters`` maps column names to functions that format the cells of that column.
    """
    formatters = formatters or {}
    cell = [formatters.get(c, lambda v: _cell(v, floatfmt)) for c in df.columns]
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for fmt, v in zip(cell, row, strict=True)) + " |"
            for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *body]) + "\n"


def write_table(df: pd.DataFrame, path: Path, floatfmt: str = ".3f",
                formatters: Formatters | None = None) -> None:
    """Write ``path`` (CSV, unformatted numbers) and a Markdown twin next to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    path.with_suffix(".md").write_text(markdown_table(df, floatfmt, formatters),
                                       encoding="utf-8")


def fmt_ci(mean: float, low: float, high: float, digits: int = 3) -> str:
    if not np.isfinite(mean):
        return "n/a"
    if not (np.isfinite(low) and np.isfinite(high)):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def fmt_p(p: Any) -> str:
    """A p-value for a table: three decimals, or "< 0.001"."""
    if p is None or p is pd.NA or not np.isfinite(p):
        return ""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _mean_sd(values: pd.Series, digits: int = 1) -> str:
    values = values.dropna()
    if values.empty:
        return "n/a"
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f} (n={len(values)})"


def _welch_p(a: pd.Series, b: pd.Series) -> float:
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def demographics_table(pheno: pd.DataFrame) -> pd.DataFrame:
    """Group characteristics with Welch t-tests (continuous) and a chi-square test (sex)."""
    asd, tc = pheno[pheno["dx"] == 1], pheno[pheno["dx"] == 0]
    sex = pd.crosstab(pheno["dx"], pheno["sex"].fillna(-1))
    p_sex = float(stats.chi2_contingency(sex)[1]) if sex.shape == (2, 2) else np.nan

    def female(group: pd.DataFrame) -> str:
        n = int((group["sex"] == 1).sum())
        return f"{n} ({100.0 * n / max(1, len(group)):.1f}%)"

    rows = [
        {"measure": "Subjects", "autism": str(len(asd)), "control": str(len(tc)), "p": np.nan},
        {"measure": "Age, years", "autism": _mean_sd(asd["age"]), "control": _mean_sd(tc["age"]),
         "p": _welch_p(asd["age"], tc["age"])},
        {"measure": "Female, n (%)", "autism": female(asd), "control": female(tc), "p": p_sex},
        {"measure": "Full-scale IQ", "autism": _mean_sd(asd["fiq"]),
         "control": _mean_sd(tc["fiq"]), "p": _welch_p(asd["fiq"], tc["fiq"])},
        {"measure": "Mean framewise displacement, mm", "autism": _mean_sd(asd["mean_fd"], 3),
         "control": _mean_sd(tc["mean_fd"], 3), "p": _welch_p(asd["mean_fd"], tc["mean_fd"])},
    ]
    return pd.DataFrame(rows)


def site_table(pheno: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for site, group in pheno.groupby("institution", sort=True):
        rows.append({"site": site, "subjects": len(group), "autism": int(group["dx"].sum()),
                     "control": int((group["dx"] == 0).sum()),
                     "age_mean": float(group["age"].mean()),
                     "female_pct": float(100.0 * (group["sex"] == 1).mean())})
    return pd.DataFrame(rows)


def pipeline_name(row: pd.Series | dict[str, Any]) -> str:
    return (f"{ATLAS_TITLES.get(row['atlas'], row['atlas'])} · "
            f"{KIND_LABELS.get(row['kind'], row['kind'])} · "
            f"{CLASSIFIER_LABELS.get(row['classifier'], row['classifier'])}")


def leaderboard(summary: pd.DataFrame, top: int | None = None) -> pd.DataFrame:
    """One row per pipeline: stratified and leave-one-site-out results side by side."""
    keys = ["atlas", "kind", "classifier"]
    out = summary[keys].drop_duplicates().reset_index(drop=True)
    idx = list(out.itertuples(index=False, name=None))  # before any metric column is added
    for scheme, tag in (("stratified", "Stratified"), ("loso", "LOSO")):
        sub = summary[summary["scheme"] == scheme].set_index(keys)
        if sub.empty:
            continue
        out[f"{tag} balanced accuracy [95% CI]"] = [
            fmt_ci(*sub.loc[k, [f"balanced_accuracy_{s}" for s in ("mean", "ci_low", "ci_high")]])
            if k in sub.index else "n/a" for k in idx]
        out[f"{tag} AUC"] = [f"{sub.loc[k, 'roc_auc_mean']:.3f}" if k in sub.index else "n/a"
                             for k in idx]
        out[f"_{tag}"] = [sub.loc[k, "balanced_accuracy_mean"] if k in sub.index else np.nan
                          for k in idx]
    sort_col = "_Stratified" if "_Stratified" in out else "_LOSO"
    out = out.sort_values(sort_col, ascending=False, kind="stable")
    out.insert(0, "pipeline", [pipeline_name(r) for _, r in out.iterrows()])
    out = out.drop(columns=[c for c in out.columns if c.startswith("_")] + keys)
    return out.head(top) if top else out


def baselines_table(baselines: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in dict.fromkeys(baselines["classifier"]):
        row = {"model": name}
        for scheme, tag in (("stratified", "Stratified"), ("loso", "LOSO")):
            sub = baselines[(baselines["classifier"] == name) & (baselines["scheme"] == scheme)]
            if not sub.empty:
                r = sub.iloc[0]
                row[f"{tag} balanced accuracy [95% CI]"] = fmt_ci(
                    r["balanced_accuracy_mean"], r["balanced_accuracy_ci_low"],
                    r["balanced_accuracy_ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report text


def _row(summary: pd.DataFrame, best: dict[str, Any], scheme: str) -> pd.Series | None:
    mask = (summary["scheme"] == scheme)
    for key in ("atlas", "kind", "classifier"):
        mask &= summary[key] == best[key]
    sub = summary[mask]
    return None if sub.empty else sub.iloc[0]


def headline(ctx: dict[str, Any]) -> list[str]:
    """Bullet points with the key numbers (shared by RESULTS.md and the README)."""
    summary, best = ctx["summary"], ctx["best"]
    lines = [f"- **Data:** {ctx['data_description']}",
             f"- **Best pipeline** ({best['selected_on']}): **{pipeline_name(best)}**"]
    for scheme in ("stratified", "loso"):
        row = _row(summary, best, scheme)
        if row is None:
            continue
        bacc = fmt_ci(row["balanced_accuracy_mean"], row["balanced_accuracy_ci_low"],
                      row["balanced_accuracy_ci_high"])
        lines.append(f"- **{SCHEME_LABELS[scheme]}:** balanced accuracy {bacc}, "
                     f"accuracy {row['accuracy_mean']:.3f}, AUC {row['roc_auc_mean']:.3f}, "
                     f"sensitivity {row['sensitivity_mean']:.3f}, "
                     f"specificity {row['specificity_mean']:.3f}")
    perm = ctx.get("permutation")
    if perm:
        scope = " within site" if perm["within_site"] else ""
        n_perm = int(perm["n_permutations"])
        # p = (1 + number of permutations scoring >= observed) / (1 + n_perm)
        at_floor = round(perm["p_value"] * (n_perm + 1)) == 1
        floor = f" (the smallest possible with {n_perm} permutations)" if at_floor else ""
        lines.append(f"- **Permutation test** ({n_perm} label permutations{scope}; "
                     f"{perm['scheme']}): observed balanced accuracy "
                     f"{perm['observed_balanced_accuracy']:.3f} vs. null mean "
                     f"{perm['null_mean']:.3f}, p = {perm['p_value']:.3f}{floor}")
    base = ctx.get("baselines")
    if base is not None and not base.empty:
        sub = base[(base["classifier"] == "Age + sex + motion + site")
                   & (base["scheme"] == "stratified")]
        if not sub.empty:
            r = sub.iloc[0]
            lines.append("- **Nuisance-only reference** (age + sex + head motion + site, "
                         "stratified CV): balanced accuracy "
                         + fmt_ci(r["balanced_accuracy_mean"], r["balanced_accuracy_ci_low"],
                                  r["balanced_accuracy_ci_high"]))
    return lines


def _figure(title: str, rel: str) -> str:
    return f"![{title}]({rel})"


def results_markdown(ctx: dict[str, Any]) -> str:
    """Full report written to ``results/<run>/RESULTS.md``."""
    fig = ctx["figures"]
    parts = [
        f"# Results: `{ctx['name']}`",
        "",
        f"_Generated {ctx['timestamp']} by abide-connectome {ctx['version']}. Figures and "
        "tables are produced by the code; do not edit by hand._",
        "",
        "## Headline",
        "",
        *headline(ctx),
        "",
    ]
    if "benchmark" in fig:
        parts += [_figure("Benchmark", fig["benchmark"]), ""]
    parts += ["## All pipelines", "",
              "Balanced accuracy is the primary metric. Stratified CV: mean over "
              f"{ctx['n_stratified_folds']} outer folds with a corrected resampled-t 95% CI "
              "(Nadeau & Bengio, 2003). Leave-one-site-out: pooled over held-out subjects with a "
              "site-level bootstrap 95% CI; its AUC is the size-weighted mean of per-site AUCs. "
              "Hyper-parameters are tuned on AUC, which ignores the decision threshold: where the "
              "tuning picks very strong regularisation (e.g. partial correlation with logistic "
              "regression), most predictions fall in the larger (control) group and balanced "
              "accuracy stays well below AUC.",
              "", markdown_table(ctx["leaderboard"]), ""]
    if ctx.get("baselines_table") is not None:
        parts += ["## Nuisance-only baselines", "",
                  "Same outer splits, logistic regression on phenotypes only. If these came close "
                  "to the connectome model, the classifier could be exploiting confounds.", "",
                  markdown_table(ctx["baselines_table"]), ""]
        if "baselines" in fig:
            parts += [_figure("Baselines", fig["baselines"]), ""]
    if ctx.get("per_site") is not None:
        parts += ["## Leave-one-site-out, by held-out site", "",
                  markdown_table(ctx["per_site"]), ""]
        if "loso_sites" in fig:
            parts += [_figure("Per-site accuracy", fig["loso_sites"]), ""]
    if "roc" in fig:
        parts += ["## ROC curves", "", _figure("ROC", fig["roc"]), ""]
    if ctx.get("permutation"):
        parts += ["## Permutation test", ""]
        if "permutation" in fig:
            parts += [_figure("Permutation null distribution", fig["permutation"]), ""]
    if ctx.get("robustness") is not None:
        parts += ["## Robustness of the best pipeline", "",
                  "Same stratified splits. `deconfound`: age, sex and mean FD regressed out of "
                  "every connection inside each training fold. `combat`: ComBat site "
                  "harmonisation fitted on the training fold (age and sex preserved).", "",
                  markdown_table(ctx["robustness"]), ""]
    if ctx.get("top_edges") is not None:
        parts += ["## Interpretation", "",
                  "Activation patterns (Haufe et al., 2014) of the best pipeline refitted on all "
                  "subjects. Positive weight = connection value higher in autism. These describe "
                  "the model, not causal mechanisms."
                  + (" Craddock CC200 parcels are named after the AAL region they overlap most "
                     "(Harvard-Oxford if none), followed by the parcel number."
                     if ctx["best"]["atlas"] == "cc200" else ""), ""]
        for key, title in (("glass_brain", "Top connections"), ("top_rois", "Top regions")):
            if key in fig:
                parts += [_figure(title, fig[key]), ""]
        parts += [markdown_table(ctx["top_edges"]), ""]
    parts += ["## Data and quality control", "", markdown_table(ctx["qc"]), "",
              markdown_table(ctx["demographics"], formatters={"p": fmt_p}), "",
              "## Software", "", markdown_table(ctx["environment"]), ""]
    return "\n".join(parts)


def readme_block(ctx: dict[str, Any], readme_dir: Path, run_dir: Path) -> str:
    """Short results section for the README (figure paths relative to the README)."""
    rel = Path(os.path.relpath(run_dir, readme_dir)).as_posix()
    lines = [README_START, "", *headline(ctx), ""]
    if "benchmark" in ctx["figures"]:
        lines += [_figure("Benchmark", f"{rel}/{ctx['figures']['benchmark']}"), ""]
    lines += ["Top pipelines:", "", markdown_table(ctx["leaderboard"].head(5)), "",
              f"Full results, baselines, per-site accuracy, robustness checks and interpretation: "
              f"[{rel}/RESULTS.md]({rel}/RESULTS.md)", "", README_END]
    return "\n".join(lines)


def update_readme(readme: Path, block: str) -> bool:
    """Replace the text between the RESULTS markers; returns False if markers are missing."""
    text = readme.read_text(encoding="utf-8")
    start, end = text.find(README_START), text.find(README_END)
    if start < 0 or end < start:
        return False
    readme.write_text(text[:start] + block + text[end + len(README_END):], encoding="utf-8")
    return True


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
