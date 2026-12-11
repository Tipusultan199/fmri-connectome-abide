"""Typed run configuration, loaded from a YAML file.

Every experiment is fully described by one YAML file in ``configs/``. Unknown keys are
rejected so that a typo cannot silently fall back to a default value.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

STAGES = ("benchmark", "baselines", "permutation", "robustness", "interpret", "report")
ABIDE_ATLASES = ("aal", "cc200", "cc400", "dosenbach160", "ez", "ho", "tt")
VALID_SOURCES = ("abide", "synthetic")
VALID_KINDS = ("correlation", "partial correlation", "tangent")
VALID_CLASSIFIERS = ("logistic_l2", "linear_svm", "ridge", "random_forest")
VALID_SCHEMES = ("stratified", "loso")
VALID_VARIANTS = ("deconfound", "combat")
VALID_SELECTION = ("roc_auc", "balanced_accuracy", "accuracy")


@dataclass
class SyntheticConfig:
    """Synthetic multi-site data with a known group effect (smoke tests and CI)."""

    n_subjects: int = 120
    n_sites: int = 4
    regions: dict[str, int] = field(default_factory=lambda: {"toy20": 20, "toy30": 30})
    min_timepoints: int = 80
    max_timepoints: int = 120
    effect_size: float = 0.12
    motion_effect: float = 0.5
    inject_flat_rois: bool = True
    seed: int = 0


@dataclass
class DataConfig:
    """Which data to load and how to quality-control it."""

    source: str = "abide"
    data_dir: str = "data"
    pipeline: str = "cpac"
    band_pass_filtering: bool = True
    global_signal_regression: bool = False
    quality_checked: bool = True
    atlases: list[str] = field(default_factory=lambda: ["cc200", "aal", "ho"])
    n_subjects: int | None = None
    min_timepoints: int = 50
    max_flat_roi_fraction: float = 0.05
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


@dataclass
class CVConfig:
    """Outer validation schemes and the inner (hyper-parameter) cross-validation."""

    schemes: list[str] = field(default_factory=lambda: ["stratified", "loso"])
    n_splits: int = 10
    n_repeats: int = 5
    inner_splits: int = 5
    selection_metric: str = "roc_auc"
    n_bootstrap: int = 2000


@dataclass
class ModelConfig:
    """Connectivity measures, classifiers and their hyper-parameter grids."""

    kinds: list[str] = field(default_factory=lambda: list(VALID_KINDS))
    classifiers: list[str] = field(default_factory=lambda: list(VALID_CLASSIFIERS))
    logistic_C: list[float] = field(default_factory=lambda: [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    svm_C: list[float] = field(default_factory=lambda: [1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ridge_alpha: list[float] = field(
        default_factory=lambda: [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
    )
    rf_n_estimators: int = 500


@dataclass
class BaselineConfig:
    """Nuisance-only models (motion, demographics, site) evaluated on the same splits."""

    enabled: bool = True


@dataclass
class PermutationConfig:
    """Label-permutation test for the best pipeline."""

    enabled: bool = True
    n_permutations: int = 1000
    within_site: bool = True


@dataclass
class RobustnessConfig:
    """Re-evaluation of the best pipeline after confound removal or site harmonisation."""

    enabled: bool = True
    variants: list[str] = field(default_factory=lambda: list(VALID_VARIANTS))


@dataclass
class InterpretConfig:
    """Model interpretation for the best pipeline."""

    enabled: bool = True
    top_k_edges: int = 20
    top_k_rois: int = 15


@dataclass
class RunConfig:
    """Complete description of one experiment."""

    name: str = "default"
    seed: int = 42
    n_jobs: int = -1
    output_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    permutation: PermutationConfig = field(default_factory=PermutationConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
    interpret: InterpretConfig = field(default_factory=InterpretConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls: type, values: dict[str, Any] | None, where: str) -> Any:
    """Instantiate a (nested) dataclass from a dict, rejecting unknown keys."""
    values = dict(values or {})
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - names)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{where}': {', '.join(unknown)}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in values:
            continue
        value = values[f.name]
        if dataclasses.is_dataclass(hints[f.name]):
            value = _build(hints[f.name], value, f"{where}.{f.name}")
        kwargs[f.name] = value
    return cls(**kwargs)


def _check_subset(values: list[str], allowed: tuple[str, ...], where: str) -> None:
    if not values:
        raise ValueError(f"'{where}' must not be empty")
    bad = [v for v in values if v not in allowed]
    if bad:
        raise ValueError(f"Invalid value(s) in '{where}': {bad}; allowed: {list(allowed)}")


def validate(cfg: RunConfig) -> RunConfig:
    """Check values and coerce numbers (PyYAML reads ``1e-5`` as a string)."""
    data, cv, models = cfg.data, cfg.cv, cfg.models
    if data.source not in VALID_SOURCES:
        raise ValueError(f"data.source must be one of {VALID_SOURCES}, got {data.source!r}")
    if data.source == "synthetic":
        missing = [a for a in data.atlases if a not in data.synthetic.regions]
        if missing:
            raise ValueError(f"data.synthetic.regions has no entry for atlas(es) {missing}")
    else:
        _check_subset(data.atlases, ABIDE_ATLASES, "data.atlases")
    if len(set(data.atlases)) != len(data.atlases):
        raise ValueError("data.atlases contains duplicates")
    if not 0.0 <= float(data.max_flat_roi_fraction) <= 1.0:
        raise ValueError("data.max_flat_roi_fraction must be between 0 and 1")

    _check_subset(cv.schemes, VALID_SCHEMES, "cv.schemes")
    if cv.selection_metric not in VALID_SELECTION:
        raise ValueError(f"cv.selection_metric must be one of {VALID_SELECTION}")
    if cv.n_splits < 2 or cv.inner_splits < 2 or cv.n_repeats < 1:
        raise ValueError("cv.n_splits and cv.inner_splits must be >= 2, cv.n_repeats >= 1")

    _check_subset(models.kinds, VALID_KINDS, "models.kinds")
    _check_subset(models.classifiers, VALID_CLASSIFIERS, "models.classifiers")
    models.logistic_C = [float(v) for v in models.logistic_C]
    models.svm_C = [float(v) for v in models.svm_C]
    models.ridge_alpha = [float(v) for v in models.ridge_alpha]
    if cfg.robustness.variants:
        _check_subset(cfg.robustness.variants, VALID_VARIANTS, "robustness.variants")
    if cfg.permutation.n_permutations < 1:
        raise ValueError("permutation.n_permutations must be >= 1")
    if cfg.interpret.top_k_edges < 1 or cfg.interpret.top_k_rois < 1:
        raise ValueError("interpret.top_k_edges and interpret.top_k_rois must be >= 1")
    data.max_flat_roi_fraction = float(data.max_flat_roi_fraction)
    data.synthetic.effect_size = float(data.synthetic.effect_size)
    data.synthetic.motion_effect = float(data.synthetic.motion_effect)
    return cfg


def load_config(path: str | Path) -> RunConfig:
    """Read and validate a YAML configuration file."""
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the top level of the config must be a mapping")
    return validate(_build(RunConfig, raw, "config"))
