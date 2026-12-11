"""ROI atlases of the ABIDE Preprocessed release: region names and MNI coordinates.

The Preprocessed Connectomes Project (PCP) publishes the atlas images and label files used to
extract the ``rois_*`` time series in ``s3://fcp-indi/data/Projects/ABIDE_Initiative/Resources``.
Two label-file formats exist:

* AAL, Harvard-Oxford, ...: comment lines starting with ``#`` then ``value,name`` rows.
* Craddock (CC200/CC400): a header ``ROI number, volume, center of mass, ...`` then rows such as
  ``1, 162, (-39.6;-85.4;1.4),["None": 0.91],["Occipital_Mid_L": 0.81]...`` that give the centre
  of mass and the overlap with anatomical atlases (Dosenbach, AAL, EZ, TT, HO).

Names and coordinates are only used for interpretation and figures, never for prediction, so
everything here degrades gracefully when a file is unavailable.
"""

from __future__ import annotations

import re
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from abide_connectome.utils import get_logger

RESOURCES_URL = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Resources"

# atlas key -> (PCP derivative, atlas image file, label file)
ATLASES: dict[str, tuple[str, str, str]] = {
    "aal": ("rois_aal", "aal_roi_atlas.nii.gz", "aal_labels.csv"),
    "cc200": ("rois_cc200", "cc200_roi_atlas.nii.gz", "CC200_ROI_labels.csv"),
    "cc400": ("rois_cc400", "cc400_roi_atlas.nii.gz", "CC400_ROI_labels.csv"),
    "dosenbach160": ("rois_dosenbach160", "dos160_roi_atlas.nii.gz", "dos160_labels.csv"),
    "ez": ("rois_ez", "ez_roi_atlas.nii.gz", "ez_labels.csv"),
    "ho": ("rois_ho", "ho_roi_atlas.nii.gz", "ho_labels.csv"),
    "tt": ("rois_tt", "tt_roi_atlas.nii.gz", "tt_labels.csv"),
}

ATLAS_TITLES = {
    "aal": "AAL (116 regions)",
    "cc200": "Craddock CC200",
    "cc400": "Craddock CC400",
    "dosenbach160": "Dosenbach 160",
    "ez": "Eickhoff-Zilles",
    "ho": "Harvard-Oxford",
    "tt": "Talairach-Tournoux",
}

_CRADDOCK_ROW = re.compile(
    r"^\s*(\d+)\s*,\s*(\d+)\s*,\s*\(\s*([-\d.]+)\s*;\s*([-\d.]+)\s*;\s*([-\d.]+)\s*\)\s*,(.*)$"
)
_OVERLAP = re.compile(r'"([^"]+)"\s*:\s*([-\d.]+)')


@dataclass
class AtlasInfo:
    """Names and MNI coordinates for the ROI columns of one atlas (after QC)."""

    labels: list[str]
    names: list[str]
    coords: np.ndarray | None


def atlas_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / "atlases"


def download(url: str, dest: Path, timeout: float = 60.0, retries: int = 3) -> Path:
    """Download ``url`` to ``dest`` unless it already exists (atomic via a .part file)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                with open(partial, "wb") as fh:
                    shutil.copyfileobj(response, fh)
            partial.replace(dest)
            return dest
        except OSError as exc:  # urllib.error.URLError is an OSError
            last_error = exc
            get_logger().warning("Download attempt %d/%d failed for %s: %s",
                                 attempt, retries, url, exc)
    raise OSError(f"Could not download {url}") from last_error


def fetch_atlas_resources(atlas: str, data_dir: str | Path) -> None:
    """Download the atlas image and label file for ``atlas`` (best effort, needs internet)."""
    if atlas not in ATLASES:
        return
    _, image_name, labels_name = ATLASES[atlas]
    for name in (image_name, labels_name):
        try:
            download(f"{RESOURCES_URL}/{name}", atlas_dir(data_dir) / name)
        except OSError as exc:
            get_logger().warning("Atlas resource %s unavailable (%s); figures will use fewer "
                                 "labels/coordinates.", name, exc)


def read_label_file(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Parse a PCP label file into ``{label: name}`` and, for Craddock files, ``{label: xyz}``."""
    names: dict[str, str] = {}
    centres: dict[str, np.ndarray] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.lower().startswith("roi number"):
            continue
        match = _CRADDOCK_ROW.match(line)
        if match:
            label = match.group(1)
            centres[label] = np.array([float(match.group(k)) for k in (3, 4, 5)])
            parts = re.split(r"\]\s*,\s*\[", match.group(6).strip())
            # parts: Dosenbach, AAL, Eickhoff-Zilles, Talairach-Tournoux, Harvard-Oxford
            best = None
            candidates = [parts[1], parts[-1]] if len(parts) > 1 else parts
            for part in candidates:
                overlaps = [n for n, _ in _OVERLAP.findall(part) if n.strip().lower() != "none"]
                if overlaps:
                    best = overlaps[0]
                    break
            names[label] = f"{best} #{label}" if best else f"region #{label}"
            continue
        value, sep, name = line.partition(",")
        value = value.strip()
        if sep and value.lstrip("-").isdigit():
            names[value] = name.strip().strip(",").strip()
    return names, centres


def label_centres(image_path: Path, labels: list[str]) -> np.ndarray:
    """Centre of mass (MNI mm) of each label value in an atlas image; NaN if absent."""
    import nibabel as nib
    from scipy import ndimage

    img = nib.load(str(image_path))
    data = np.asarray(img.dataobj)
    data = np.squeeze(data)
    if data.ndim != 3:
        raise ValueError(f"{image_path} is not a 3D label image (shape {data.shape})")
    data = np.rint(data).astype(np.int64)
    values = [int(round(float(lab))) for lab in labels]
    present = set(np.unique(data).tolist())
    coords = np.full((len(values), 3), np.nan)
    found = [k for k, v in enumerate(values) if v in present and v != 0]
    if found:
        centres = ndimage.center_of_mass(np.ones(data.shape), labels=data,
                                         index=[values[k] for k in found])
        voxels = np.asarray(centres, dtype=float).reshape(len(found), 3)
        coords[found] = nib.affines.apply_affine(img.affine, voxels)
    return coords


def atlas_info(atlas: str, data_dir: str | Path, labels: list[str]) -> AtlasInfo:
    """Names and coordinates for ``labels`` (the ROI columns that survived QC)."""
    logger = get_logger()
    names = [f"{atlas.upper()} {lab}" for lab in labels]
    coords: np.ndarray | None = None
    if atlas not in ATLASES:
        return AtlasInfo(list(labels), names, None)
    _, image_name, labels_name = ATLASES[atlas]
    label_path = atlas_dir(data_dir) / labels_name
    image_path = atlas_dir(data_dir) / image_name
    centres: dict[str, np.ndarray] = {}
    if label_path.exists():
        try:
            mapping, centres = read_label_file(label_path)
            names = [mapping.get(lab, f"{atlas.upper()} {lab}") for lab in labels]
        except (OSError, ValueError) as exc:
            logger.warning("Could not parse %s: %s", label_path, exc)
    if image_path.exists():
        try:
            coords = label_centres(image_path, labels)
        except (OSError, ValueError) as exc:
            logger.warning("Could not compute ROI centres from %s: %s", image_path, exc)
    if (coords is None or np.isnan(coords).all()) and centres:
        coords = np.array([centres.get(lab, np.full(3, np.nan)) for lab in labels], dtype=float)
    return AtlasInfo(list(labels), names, coords)
