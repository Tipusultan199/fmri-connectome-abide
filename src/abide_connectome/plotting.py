"""Static figures (PNG) for the README and the results report.

Style: a validated colour-blind-safe categorical palette (slot 1 blue, slot 2 orange), a
blue-grey-red diverging map for signed weights, thin marks, hairline grey axes and grid, and
titles that describe what is shown. Every figure has a table twin in ``tables/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from abide_connectome.atlases import ATLAS_TITLES
from abide_connectome.connectome import KIND_LABELS
from abide_connectome.evaluation import BASELINES, SCHEME_LABELS
from abide_connectome.models import CLASSIFIER_LABELS

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
ORANGE = "#f47230"
NEUTRAL = "#efefef"
RED = "#ec4647"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", [BLUE, NEUTRAL, RED])
SCHEME_STYLE = {
    "stratified": {"color": BLUE, "marker": "o"},
    "loso": {"color": ORANGE, "marker": "D"},
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "axes.labelcolor": INK_SECONDARY,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "text.color": INK,
}
CHANCE = 0.5
METRIC = "balanced_accuracy"


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    return path


def _pipeline_label(kind: str, classifier: str) -> str:
    return f"{KIND_LABELS.get(kind, kind)} · {CLASSIFIER_LABELS.get(classifier, classifier)}"


def _dot_rows(ax, frame: pd.DataFrame, positions: dict[str, float], schemes: list[str],
              offsets: dict[str, float]) -> None:
    """Mean (marker) and 95% CI (line) per row label, one colour per validation scheme."""
    for scheme in schemes:
        sub = frame[frame["scheme"] == scheme]
        ys = [positions[label] + offsets[scheme] for label in sub["row"]]
        style = SCHEME_STYLE[scheme]
        ax.hlines(ys, sub[f"{METRIC}_ci_low"], sub[f"{METRIC}_ci_high"], color=style["color"],
                  lw=1.5, zorder=2)
        ax.plot(sub[f"{METRIC}_mean"], ys, linestyle="none", marker=style["marker"], ms=5,
                color=style["color"], mec="white", mew=0.8, zorder=3)


def _scheme_handles(schemes: list[str]) -> list[Line2D]:
    return [Line2D([], [], color=SCHEME_STYLE[s]["color"], marker=SCHEME_STYLE[s]["marker"],
                   lw=1.5, label=SCHEME_LABELS[s]) for s in schemes]


def _offsets(schemes: list[str]) -> dict[str, float]:
    return {s: (i - (len(schemes) - 1) / 2) * 0.3 for i, s in enumerate(schemes)}


def plot_benchmark(summary: pd.DataFrame, path: Path) -> Path:
    """Balanced accuracy of every atlas x measure x classifier, both validation schemes."""
    atlases = list(dict.fromkeys(summary["atlas"]))
    kinds = [k for k in KIND_LABELS if k in set(summary["kind"])]
    classifiers = [c for c in CLASSIFIER_LABELS if c in set(summary["classifier"])]
    labels = [_pipeline_label(k, c) for k in kinds for c in classifiers]
    positions = {label: i for i, label in enumerate(labels)}
    schemes = [s for s in SCHEME_STYLE if s in set(summary["scheme"])]
    frame = summary.assign(row=[_pipeline_label(k, c)
                                for k, c in zip(summary["kind"], summary["classifier"],
                                                strict=True)])
    low = min(float(np.nanmin(frame[f"{METRIC}_ci_low"])), CHANCE)
    high = float(np.nanmax(frame[f"{METRIC}_ci_high"]))
    head_height, body_height = 0.65, 1.3 + 0.3 * len(labels)
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(2.2 + 2.6 * len(atlases), head_height + body_height),
                     layout="constrained")
        # Title and legend get their own strip: a figure-level "outside" legend would be
        # drawn on top of the suptitle by the constrained layout engine.
        head, body = fig.subfigures(2, 1, height_ratios=[head_height, body_height])
        head.text(0.5, 0.98, "Balanced accuracy of each connectome pipeline", ha="center",
                  va="top", color=INK, fontsize=11)
        head.legend(handles=_scheme_handles(schemes), loc="lower center", ncol=len(schemes))
        axes = body.subplots(1, len(atlases), sharey=True, sharex=True, squeeze=False)[0]
        for ax, atlas in zip(axes, atlases, strict=True):
            ax.axvline(CHANCE, color=AXIS, lw=1.0, zorder=1)
            for boundary in range(1, len(kinds)):
                ax.axhline(boundary * len(classifiers) - 0.5, color=GRID, lw=0.8, zorder=0)
            _dot_rows(ax, frame[frame["atlas"] == atlas], positions, schemes, _offsets(schemes))
            ax.set_title(ATLAS_TITLES.get(atlas, atlas))
            ax.grid(axis="x")
            ax.set_axisbelow(True)
        axes[0].set_yticks(range(len(labels)), labels)
        axes[0].set_ylim(len(labels) - 0.5, -0.5)
        axes[0].set_xlim(low - 0.03, high + 0.03)
        body.supxlabel("Balanced accuracy: marker = mean, line = 95% CI, grey line = chance (0.5)",
                       color=INK_SECONDARY, fontsize=8.5)
        return _save(fig, path)


def plot_baselines(baselines: pd.DataFrame, best_rows: pd.DataFrame, path: Path) -> Path:
    """Nuisance-only models next to the best connectome pipeline."""
    atlas = best_rows["atlas"].iloc[0]
    best_label = (f"Best connectome:\n{ATLAS_TITLES.get(atlas, atlas)} · "
                  + _pipeline_label(best_rows["kind"].iloc[0], best_rows["classifier"].iloc[0]))
    frame = pd.concat([baselines.assign(row=baselines["classifier"]),
                       best_rows.assign(row=best_label)], ignore_index=True)
    labels = [name for name in BASELINES if name in set(frame["row"])] + [best_label]
    positions = {label: i for i, label in enumerate(labels)}
    schemes = [s for s in SCHEME_STYLE if s in set(frame["scheme"])]
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(7.2, 1.6 + 0.36 * len(labels)), layout="constrained")
        ax = fig.subplots()
        ax.axvline(CHANCE, color=AXIS, lw=1.0, zorder=1)
        ax.axhline(len(labels) - 1.5, color=GRID, lw=0.8, zorder=0)
        _dot_rows(ax, frame, positions, schemes, _offsets(schemes))
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel("Balanced accuracy (marker = mean, line = 95% CI)")
        ax.set_title("Connectome model versus nuisance-only models", loc="left")
        # Nuisance models sit near chance and the connectome row is last, so the upper right
        # of the axes is empty.
        ax.legend(handles=_scheme_handles(schemes), loc="upper right")
        return _save(fig, path)


def plot_loso_sites(per_site: pd.DataFrame, pooled: float, path: Path) -> Path:
    """Balanced accuracy on each held-out site for the best pipeline."""
    frame = per_site.sort_values("balanced_accuracy").reset_index(drop=True)
    ys = np.arange(len(frame))
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(6.4, 1.3 + 0.26 * len(frame)), layout="constrained")
        ax = fig.subplots()
        ax.axvline(CHANCE, color=AXIS, lw=1.0, zorder=1)
        ax.hlines(ys, CHANCE, frame["balanced_accuracy"], color=BLUE, lw=1.5, zorder=2)
        ax.plot(frame["balanced_accuracy"], ys, "o", ms=5, color=BLUE, mec="white", mew=0.8,
                zorder=3)
        ax.axvline(pooled, color=INK_SECONDARY, lw=1.0, zorder=1)
        ax.annotate(f"pooled {pooled:.2f}", xy=(pooled, len(frame) - 0.4),
                    xytext=(4, 0), textcoords="offset points", color=INK_SECONDARY, fontsize=8)
        ax.set_yticks(ys, [f"{s} (n={n})" for s, n in zip(frame["site"], frame["n"], strict=True)])
        ax.set_ylim(-0.6, len(frame) - 0.2)
        lowest = float(np.nanmin(frame["balanced_accuracy"]))
        ax.set_xlim(min(0.4, np.floor((lowest - 0.02) * 10) / 10), 1.03)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel("Balanced accuracy on the held-out site")
        ax.set_title("Leave-one-site-out: accuracy on each unseen site", loc="left")
        return _save(fig, path)


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], path: Path) -> Path:
    """Fold-averaged ROC curves of the best pipeline, one per validation scheme."""
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(4.6, 4.4), layout="constrained")
        ax = fig.subplots()
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1.0, zorder=1)
        # ROC curves share both end points, so they are named in the legend (with their AUC)
        # rather than labelled at the line ends.
        for scheme, (fpr, tpr, auc) in curves.items():
            ax.plot(fpr, tpr, color=SCHEME_STYLE[scheme]["color"], lw=2.0, zorder=2,
                    label=f"{SCHEME_LABELS[scheme]} (AUC {auc:.2f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_aspect("equal")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        ax.set_title("ROC of the best pipeline (mean over outer folds)", loc="left")
        ax.legend(loc="lower right", fontsize=8)
        return _save(fig, path)


def plot_permutation(null: np.ndarray, observed: float, p_value: float, path: Path,
                     within_site: bool = True) -> Path:
    """Null distribution of CV balanced accuracy under (within-site) label permutation."""
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(6.0, 3.4), layout="constrained")
        ax = fig.subplots()
        bins = int(np.clip(len(null) // 5, 10, 40))
        ax.hist(null, bins=bins, color=BLUE, edgecolor="white", linewidth=1.0, zorder=2)
        ax.axvline(observed, color=INK, lw=1.5, zorder=3)
        top = ax.get_ylim()[1]
        ax.annotate(f"observed {observed:.3f}\np = {p_value:.3f}", xy=(observed, top * 0.92),
                    xytext=(-6, 0), textcoords="offset points", ha="right", va="top",
                    color=INK, fontsize=8)
        ax.set_xlim(min(float(null.min()), observed) - 0.03, max(float(null.max()), observed)
                    + 0.03)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xlabel("Cross-validated balanced accuracy")
        ax.set_ylabel("Permutations")
        scope = " within site" if within_site else ""
        ax.set_title(f"Null distribution from {len(null)} label permutations{scope}", loc="left")
        return _save(fig, path)


def plot_top_rois(rois: pd.DataFrame, k: int, path: Path) -> Path:
    """Regions whose connections carry the most model weight."""
    top = rois.head(k).iloc[::-1]
    names = [str(n) if len(str(n)) <= 40 else str(n)[:39] + "…" for n in top["name"]]
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(6.4, 1.2 + 0.26 * len(top)), layout="constrained")
        ax = fig.subplots()
        ax.barh(np.arange(len(top)), top["strength"], height=0.6, color=BLUE, zorder=2)
        ax.set_yticks(np.arange(len(top)), names)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel("Summed |activation pattern| over the region's connections")
        ax.set_title(f"Top {len(top)} regions by summed pattern weight", loc="left")
        return _save(fig, path)


def plot_glass_brain(edges: pd.DataFrame, coords: np.ndarray, k: int, path: Path,
                     title: str) -> Path | None:
    """Top-k connections on a glass brain (red: higher in autism, blue: lower)."""
    coords = np.asarray(coords, dtype=float)
    finite = np.isfinite(coords).all(axis=1)
    top = edges[finite[edges["roi_a"]] & finite[edges["roi_b"]]].head(k)
    if top.empty:
        return None
    matplotlib.use("Agg", force=True)
    from nilearn import plotting

    nodes = sorted(set(top["roi_a"]) | set(top["roi_b"]))
    index = {node: i for i, node in enumerate(nodes)}
    adjacency = np.zeros((len(nodes), len(nodes)))
    for a, b, w in zip(top["roi_a"], top["roi_b"], top["weight"], strict=True):
        adjacency[index[a], index[b]] = adjacency[index[b], index[a]] = w
    vmax = float(np.abs(top["weight"]).max())
    path.parent.mkdir(parents=True, exist_ok=True)
    display = plotting.plot_connectome(
        adjacency, coords[nodes], node_color=INK_SECONDARY, node_size=14,
        edge_cmap=DIVERGING, edge_vmin=-vmax, edge_vmax=vmax, display_mode="ortho",
        colorbar=True, edge_kwargs={"linewidth": 1.8},
    )
    display.title(f"{title}\nred: higher in autism, blue: lower in autism", size=10,
                  color=INK, bgcolor="white")
    display.savefig(str(path), dpi=200)
    display.close()
    return path
