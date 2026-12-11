"""Data loading (ABIDE I Preprocessed or a synthetic stand-in) and quality control.

ABIDE ROI time series come from the Preprocessed Connectomes Project, downloaded with
:func:`nilearn.datasets.fetch_abide_pcp`. ``prepare_abide`` downloads once and writes a compact
cache (``data/cache/<pipeline>_<strategy>_<qc>/``) so that compute nodes without internet access
never need the network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from abide_connectome.atlases import ATLASES, fetch_atlas_resources
from abide_connectome.config import DataConfig, SyntheticConfig
from abide_connectome.utils import get_logger

FLAT_STD = 1e-8  # a ROI time series with a smaller standard deviation is treated as empty
MISSING_CODE = -999.0  # ABIDE codes missing phenotypes as -9999
PHENOTYPE_COLUMNS = [
    "subject_id", "file_id", "site", "institution", "dx", "age", "sex", "fiq", "mean_fd",
]


@dataclass
class Dataset:
    """Subjects (rows of ``phenotypes``) and one list of ROI time series per atlas.

    ``phenotypes`` columns: subject_id, file_id, site, institution, dx (1 = autism, 0 = typical
    control), age, sex (1 = female), fiq, mean_fd. Each time series is ``(time points, ROIs)``.
    """

    phenotypes: pd.DataFrame
    timeseries: dict[str, list[np.ndarray]]
    roi_labels: dict[str, list[str]]
    source: str = "abide"
    coords: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_subjects(self) -> int:
        return len(self.phenotypes)

    @property
    def y(self) -> np.ndarray:
        return self.phenotypes["dx"].to_numpy(dtype=int)

    @property
    def sites(self) -> np.ndarray:
        return self.phenotypes["site"].astype(str).to_numpy()

    @property
    def institutions(self) -> np.ndarray:
        return self.phenotypes["institution"].astype(str).to_numpy()

    def subset(self, index: np.ndarray) -> Dataset:
        index = np.asarray(index, dtype=int)
        return Dataset(
            phenotypes=self.phenotypes.iloc[index].reset_index(drop=True),
            timeseries={atlas: [ts[i] for i in index] for atlas, ts in self.timeseries.items()},
            roi_labels={atlas: list(labels) for atlas, labels in self.roi_labels.items()},
            source=self.source,
            coords=dict(self.coords),
        )


@dataclass
class PackedSeries:
    """All subjects' time series of one atlas in a single array.

    Passing one large array (instead of a list of small ones) lets joblib memory-map it once
    and share it between worker processes.
    """

    data: np.ndarray
    offsets: np.ndarray

    @classmethod
    def from_list(cls, series: list[np.ndarray]) -> PackedSeries:
        lengths = np.array([s.shape[0] for s in series], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        data = np.ascontiguousarray(np.concatenate(series, axis=0), dtype=np.float32)
        return cls(data=data, offsets=offsets)

    def take(self, index: np.ndarray) -> list[np.ndarray]:
        return [
            np.asarray(self.data[self.offsets[i]:self.offsets[i + 1]], dtype=np.float64)
            for i in index
        ]


# ----------------------------------------------------------------------------- phenotypes


def institution_of(site: str) -> str:
    """Merge ABIDE sub-samples of one institution (UM_1/UM_2 -> UM, LEUVEN_1 -> LEUVEN)."""
    site = str(site).strip().upper()
    for suffix in ("_1", "_2"):
        if site.endswith(suffix):
            return site[: -len(suffix)]
    return site


def _find_column(df: pd.DataFrame, *candidates: str, required: bool = True) -> str | None:
    lookup = {str(col).lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    if required:
        raise KeyError(f"Phenotypic table has none of {candidates}; columns: {list(df.columns)}")
    return None


def _numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    return values.where(values > MISSING_CODE)


def normalize_phenotypes(raw: pd.DataFrame) -> pd.DataFrame:
    """Map the PCP phenotypic table to the columns used here (see :class:`Dataset`)."""
    df = pd.DataFrame(raw).reset_index(drop=True)
    for col in df.columns:  # older nilearn versions returned byte strings
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: v.decode() if isinstance(v, bytes) else v)

    dx = pd.to_numeric(df[_find_column(df, "DX_GROUP")], errors="coerce")
    if not dx.isin([1, 2]).all():
        raise ValueError("DX_GROUP must be 1 (autism) or 2 (control) for every subject")
    sex = pd.to_numeric(df[_find_column(df, "SEX")], errors="coerce")
    out = pd.DataFrame({
        "subject_id": pd.to_numeric(df[_find_column(df, "SUB_ID", "subject")], errors="coerce"),
        "file_id": df[_find_column(df, "FILE_ID")].astype(str).str.strip(),
        "site": df[_find_column(df, "SITE_ID")].astype(str).str.strip().str.upper(),
        "dx": (dx == 1).astype(int),
        "age": _numeric(df[_find_column(df, "AGE_AT_SCAN")]),
        "sex": np.where(sex == 2, 1.0, np.where(sex == 1, 0.0, np.nan)),
    })
    fiq = _find_column(df, "FIQ", required=False)
    out["fiq"] = _numeric(df[fiq]) if fiq else np.nan
    fd = _find_column(df, "func_mean_fd", required=False)
    out["mean_fd"] = _numeric(df[fd]) if fd else np.nan
    out["institution"] = out["site"].map(institution_of)
    return out[PHENOTYPE_COLUMNS]


# ----------------------------------------------------------------------------- ABIDE


def strategy_name(cfg: DataConfig) -> str:
    """PCP folder name of the denoising strategy, e.g. ``filt_noglobal``."""
    band = "" if cfg.band_pass_filtering else "no"
    gsr = "" if cfg.global_signal_regression else "no"
    return f"{band}filt_{gsr}global"


def cache_dir(cfg: DataConfig) -> Path:
    tag = f"{cfg.pipeline}_{strategy_name(cfg)}_{'qc' if cfg.quality_checked else 'all'}"
    if cfg.n_subjects:
        tag += f"_n{cfg.n_subjects}"
    return Path(cfg.data_dir) / "cache" / tag


def read_1d_header(path: Path) -> list[str] | None:
    """ROI labels from the first line of a PCP ``.1D`` file (``#2001<TAB>#2002 ...``)."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        first = handle.readline().strip()
    if not first.startswith("#"):
        return None
    labels = []
    for token in first.split():
        token = token.strip().lstrip("#").strip()
        if token.lower().startswith("mean_"):
            token = token[5:]
        if token:
            labels.append(token)
    return labels or None


def _cache_complete(cfg: DataConfig) -> bool:
    out = cache_dir(cfg)
    return (out / "phenotypes.csv").exists() and all(
        (out / f"{atlas}.joblib").exists() for atlas in cfg.atlases
    )


def prepare_abide(cfg: DataConfig) -> Path:
    """Download (if needed) and cache phenotypes, ROI time series and atlas files.

    Needs internet access. Run it once on a login node: ``abide-connectome prepare``.
    """
    from nilearn.datasets import fetch_abide_pcp

    logger = get_logger()
    out = cache_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    pheno_path = out / "phenotypes.csv"
    missing = [a for a in cfg.atlases if not (out / f"{a}.joblib").exists()]
    if not pheno_path.exists():
        missing = list(cfg.atlases)
    if missing:
        derivatives = [ATLASES[atlas][0] for atlas in missing]
        logger.info("Fetching ABIDE I Preprocessed (%s, %s, quality_checked=%s): %s",
                    cfg.pipeline, strategy_name(cfg), cfg.quality_checked, ", ".join(derivatives))
        bunch = fetch_abide_pcp(
            data_dir=cfg.data_dir,
            n_subjects=cfg.n_subjects,
            pipeline=cfg.pipeline,
            band_pass_filtering=cfg.band_pass_filtering,
            global_signal_regression=cfg.global_signal_regression,
            derivatives=derivatives,
            quality_checked=cfg.quality_checked,
            verbose=1,
        )
        pheno = normalize_phenotypes(bunch["phenotypic"])
        if pheno_path.exists():
            cached = pd.read_csv(pheno_path, dtype={"file_id": str})
            if cached["file_id"].tolist() != pheno["file_id"].tolist():
                raise RuntimeError(f"Subject list changed; delete {out} and run prepare again.")
        pheno.to_csv(pheno_path, index=False)
        raw_dir = Path(cfg.data_dir) / "ABIDE_pcp" / cfg.pipeline / strategy_name(cfg)
        for atlas in missing:
            derivative = ATLASES[atlas][0]
            series = []
            for item in bunch[derivative]:
                array = np.loadtxt(item) if isinstance(item, (str, Path)) else np.asarray(item)
                array = np.asarray(array, dtype=np.float32)
                series.append(array[:, None] if array.ndim == 1 else array)
            n_rois = series[0].shape[1]
            header_file = raw_dir / f"{pheno['file_id'].iloc[0]}_{derivative}.1D"
            header = read_1d_header(header_file) if header_file.exists() else None
            labels = header if header and len(header) == n_rois else [
                str(k + 1) for k in range(n_rois)
            ]
            payload = {"file_id": pheno["file_id"].tolist(), "timeseries": series,
                       "roi_labels": labels}
            joblib.dump(payload, out / f"{atlas}.joblib", compress=3)
            logger.info("Cached %s: %d subjects x %d ROIs -> %s", atlas, len(series), n_rois,
                        out / f"{atlas}.joblib")
    for atlas in cfg.atlases:
        fetch_atlas_resources(atlas, cfg.data_dir)
    return out


def load_abide(cfg: DataConfig) -> Dataset:
    """Load the cached ABIDE data (downloading first if the cache is incomplete)."""
    if not _cache_complete(cfg):
        get_logger().info("Data cache incomplete: downloading now. On a cluster, run "
                          "'abide-connectome prepare' on a login node first.")
        prepare_abide(cfg)
    out = cache_dir(cfg)
    pheno = pd.read_csv(out / "phenotypes.csv",
                        dtype={"file_id": str, "site": str, "institution": str})
    timeseries: dict[str, list[np.ndarray]] = {}
    labels: dict[str, list[str]] = {}
    for atlas in cfg.atlases:
        blob = joblib.load(out / f"{atlas}.joblib")
        if list(blob["file_id"]) != pheno["file_id"].tolist():
            raise RuntimeError(f"Cache for {atlas} does not match phenotypes.csv; delete {out} "
                               "and run 'abide-connectome prepare' again.")
        timeseries[atlas] = [np.asarray(s, dtype=np.float32) for s in blob["timeseries"]]
        labels[atlas] = [str(lab) for lab in blob["roi_labels"]]
    return Dataset(phenotypes=pheno, timeseries=timeseries, roi_labels=labels, source="abide")


# ----------------------------------------------------------------------------- synthetic


def _sym_noise(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    noise = rng.normal(0.0, scale, size=(n, n))
    noise = (noise + noise.T) / 2.0
    np.fill_diagonal(noise, 0.0)
    return noise


def _nearest_correlation(matrix: np.ndarray, floor: float = 0.05) -> np.ndarray:
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    spd = (vectors * np.maximum(values, floor)) @ vectors.T
    scale = np.sqrt(np.diag(spd))
    return spd / np.outer(scale, scale)


def _brain_coords(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random points inside an ellipsoid roughly covering the MNI brain (for figures)."""
    points = []
    while len(points) < n:
        p = rng.uniform(-1.0, 1.0, size=3)
        if (p**2).sum() <= 1.0:
            points.append(p)
    return np.asarray(points) * np.array([62.0, 90.0, 55.0]) + np.array([0.0, -18.0, 15.0])


def make_synthetic(cfg: SyntheticConfig, atlases: list[str]) -> Dataset:
    """Multi-site data with a known group effect, site effects and a motion confound.

    Autism-labelled subjects have weaker connectivity between networks 0 and 1 and stronger
    connectivity within network 2. Sites differ in class balance, connectivity offsets and
    signal scale, and autism-labelled subjects move more, which inflates all correlations.
    """
    rng = np.random.default_rng(cfg.seed)
    n, n_sites = cfg.n_subjects, cfg.n_sites
    site_idx = rng.permutation(np.arange(n) % n_sites)
    asd_rate = np.linspace(0.35, 0.6, n_sites)
    dx = (rng.random(n) < asd_rate[site_idx]).astype(int)
    pheno = pd.DataFrame({
        "subject_id": np.arange(1, n + 1),
        "file_id": [f"SYN_{i:04d}" for i in range(n)],
        "site": [f"SITE{k + 1}" for k in site_idx],
        "dx": dx,
        "age": np.clip(rng.normal(12.0 + 3.0 * site_idx, 3.0), 6.0, 60.0),
        "sex": (rng.random(n) < np.where(dx == 1, 0.12, 0.25)).astype(float),
        "fiq": np.round(rng.normal(np.where(dx == 1, 104.0, 111.0), 14.0)),
        "mean_fd": rng.lognormal(np.log(0.12) + 0.25 * dx, 0.4),
    })
    pheno["institution"] = pheno["site"].map(institution_of)
    pheno = pheno[PHENOTYPE_COLUMNS]
    lengths = rng.integers(cfg.min_timepoints, cfg.max_timepoints + 1, size=n)
    motion = pheno["mean_fd"].to_numpy() / 0.12

    timeseries, labels, coords = {}, {}, {}
    for a, atlas in enumerate(atlases):
        r = int(cfg.regions[atlas])
        arng = np.random.default_rng(cfg.seed + 1000 * (a + 1))
        network = np.arange(r) * 4 // r
        same = network[:, None] == network[None, :]
        base = np.where(same, 0.45, 0.10)
        effect = np.zeros((r, r))
        between = (network[:, None] == 0) & (network[None, :] == 1)
        effect[between | between.T] = -cfg.effect_size
        effect[(network[:, None] == 2) & (network[None, :] == 2)] = cfg.effect_size
        site_shift = [_sym_noise(arng, r, 0.05) for _ in range(n_sites)]
        gain = arng.uniform(0.5, 2.0, size=n_sites)
        series = []
        for i in range(n):
            target = base + dx[i] * effect + site_shift[site_idx[i]] + _sym_noise(arng, r, 0.04)
            np.fill_diagonal(target, 1.0)
            chol = np.linalg.cholesky(_nearest_correlation(target))
            signal = arng.standard_normal((lengths[i], r)) @ chol.T
            shared = arng.standard_normal((lengths[i], 1))
            signal += 0.3 * cfg.motion_effect * motion[i] * shared
            offset = arng.normal(0.0, 5.0, size=r)
            series.append((gain[site_idx[i]] * signal + offset).astype(np.float32))
        timeseries[atlas] = series
        labels[atlas] = [str(k + 1) for k in range(r)]
        coords[atlas] = _brain_coords(arng, r)

    if cfg.inject_flat_rois and atlases:
        first = timeseries[atlases[0]]
        for i in rng.choice(n, size=max(1, n // 10), replace=False):
            first[i][:, 0] = 0.0  # ROI 1 empty in 10% of subjects -> ROI dropped by QC
        for i in rng.choice(n, size=2, replace=False):
            first[i][:, 1] = 0.0  # ROI 2 empty in 2 subjects -> those subjects excluded
    return Dataset(phenotypes=pheno, timeseries=timeseries, roi_labels=labels,
                   source="synthetic", coords=coords)


# ----------------------------------------------------------------------------- QC


def empty_rois(series: np.ndarray) -> np.ndarray:
    """ROIs (columns) without a usable signal: non-finite values or (near-)zero variance.

    PCP writes ROIs that fall outside a subject's brain mask or field of view as flat columns.
    """
    finite = np.isfinite(series).all(axis=0)
    spread = np.std(np.where(np.isfinite(series), series, 0.0), axis=0)
    return ~finite | (spread < FLAT_STD)


def quality_control(ds: Dataset, cfg: DataConfig) -> tuple[Dataset, pd.DataFrame]:
    """Remove unusable subjects and ROIs, identically for every atlas.

    1. Subjects with fewer than ``min_timepoints`` volumes are excluded.
    2. Per atlas, ROIs that are empty (flat or non-finite; usually outside the field of view) in
       more than ``max_flat_roi_fraction`` of subjects are dropped for everyone.
    3. Subjects that still have an empty ROI are excluded, so all atlases share one subject set.
    """
    logger = get_logger()
    keep = np.ones(ds.n_subjects, dtype=bool)
    rows = [{"step": "loaded", "atlas": "all", "subjects": ds.n_subjects, "rois": None,
             "detail": ""}]
    for series in ds.timeseries.values():
        keep &= np.array([s.shape[0] for s in series]) >= cfg.min_timepoints
    rows.append({"step": f">= {cfg.min_timepoints} time points", "atlas": "all",
                 "subjects": int(keep.sum()), "rois": None, "detail": ""})

    roi_masks: dict[str, np.ndarray] = {}
    for atlas, series in ds.timeseries.items():
        widths = {s.shape[1] for s in series}
        if len(widths) != 1:
            raise ValueError(f"{atlas}: subjects have different numbers of ROIs {sorted(widths)}")
        flat = np.vstack([empty_rois(s) for s in series])
        fraction = flat[keep].mean(axis=0) if keep.any() else np.zeros(flat.shape[1])
        roi_keep = fraction <= cfg.max_flat_roi_fraction
        roi_masks[atlas] = roi_keep
        dropped = [ds.roi_labels[atlas][k] for k in np.flatnonzero(~roi_keep)]
        detail = f"{len(dropped)} ROI(s) dropped"
        if dropped:
            detail += f" (labels: {', '.join(dropped[:25])}{', ...' if len(dropped) > 25 else ''})"
        rows.append({"step": f"drop ROIs empty in > {cfg.max_flat_roi_fraction:.0%} of subjects",
                     "atlas": atlas, "subjects": int(keep.sum()), "rois": int(roi_keep.sum()),
                     "detail": detail})
        before = int(keep.sum())
        keep &= ~flat[:, roi_keep].any(axis=1)
        rows.append({"step": "exclude subjects with an empty ROI", "atlas": atlas,
                     "subjects": int(keep.sum()), "rois": int(roi_keep.sum()),
                     "detail": f"excluded {before - int(keep.sum())}"})

    clean = ds.subset(np.flatnonzero(keep))
    for atlas, mask in roi_masks.items():
        clean.timeseries[atlas] = [
            np.ascontiguousarray(s[:, mask]) for s in clean.timeseries[atlas]
        ]
        clean.roi_labels[atlas] = [lab for lab, k in zip(ds.roi_labels[atlas], mask, strict=True)
                                   if k]
        if atlas in clean.coords:
            clean.coords[atlas] = clean.coords[atlas][mask]
    rows.append({"step": "final", "atlas": "all", "subjects": clean.n_subjects, "rois": None,
                 "detail": f"{int(clean.y.sum())} autism, {int((clean.y == 0).sum())} control, "
                           f"{len(set(clean.institutions))} sites"})
    report = pd.DataFrame(rows)
    report["rois"] = report["rois"].astype("Int64")  # integers with blanks, not floats
    logger.info("QC: %d of %d subjects kept (%s)", clean.n_subjects, ds.n_subjects,
                rows[-1]["detail"])
    return clean, report


def load_dataset(cfg: DataConfig) -> tuple[Dataset, pd.DataFrame]:
    """Load the configured data source and apply quality control."""
    if cfg.source == "synthetic":
        ds = make_synthetic(cfg.synthetic, cfg.atlases)
    else:
        ds = load_abide(cfg)
    return quality_control(ds, cfg)
