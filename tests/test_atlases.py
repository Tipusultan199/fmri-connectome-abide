from __future__ import annotations

import numpy as np
import pytest

from abide_connectome.atlases import atlas_info, label_centres, read_label_file

# Same layout as the PCP file CC200_ROI_labels.csv: overlaps with Dosenbach, AAL,
# Eickhoff-Zilles, Talairach-Tournoux and Harvard-Oxford, in that order.
CRADDOCK = "\n".join([
    "ROI number, volume, center of mass,Dosenbach,AAL,Eickhoff-Zilles,Talairach-Tournoux,"
    "Harvard-Oxford",
    '1, 162, (-39.6;-85.4;1.4),["None": 0.91],["Occipital_Mid_L": 0.81]'
    '["Occipital_Inf_L": 0.19],["Left Middle Occipital Gyrus": 0.70],'
    '["Left Middle Occipital Gyrus": 0.69],'
    '["Left Lateral Occipital Cortex; inferior division": 0.70]',
    '2, 120, (10.0;20.5;-3.0),["None": 1.00],["None": 1.00],["None": 1.00],["None": 1.00],'
    '["Right Insular Cortex": 0.55]',
    '3, 80, (0.0;0.0;0.0),["None": 1.00],["None": 1.00],["None": 1.00],["None": 1.00],'
    '["None": 1.00]',
]) + "\n"


def test_read_label_file_value_name(tmp_path):
    path = tmp_path / "aal_labels.csv"
    path.write_text("# AAL atlas\n# label,name\n2001,Precentral_L\n2002,Precentral_R\n",
                    encoding="utf-8")
    names, centres = read_label_file(path)
    assert names == {"2001": "Precentral_L", "2002": "Precentral_R"}
    assert centres == {}


def test_read_label_file_craddock(tmp_path):
    path = tmp_path / "CC200_ROI_labels.csv"
    path.write_text(CRADDOCK, encoding="utf-8")
    names, centres = read_label_file(path)
    assert names["1"] == "Occipital_Mid_L #1"  # largest AAL overlap
    assert names["2"] == "Right Insular Cortex #2"  # falls back to Harvard-Oxford
    assert names["3"] == "region #3"
    np.testing.assert_allclose(centres["2"], [10.0, 20.5, -3.0])


def test_label_centres(tmp_path):
    nib = pytest.importorskip("nibabel")
    data = np.zeros((10, 10, 10), dtype=np.int16)
    data[2:4, 2:4, 2:4] = 5  # centre of mass at voxel (2.5, 2.5, 2.5)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -10.0
    path = tmp_path / "atlas.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), str(path))
    coords = label_centres(path, ["5", "7"])
    np.testing.assert_allclose(coords[0], [-5.0, -5.0, -5.0])
    assert np.isnan(coords[1]).all()  # label 7 is not in the image


def test_atlas_info_without_files(tmp_path):
    info = atlas_info("aal", tmp_path, ["2001", "2002"])
    assert info.names == ["AAL 2001", "AAL 2002"]
    assert info.coords is None


def test_atlas_info_uses_craddock_centres(tmp_path):
    (tmp_path / "atlases").mkdir()
    (tmp_path / "atlases" / "CC200_ROI_labels.csv").write_text(CRADDOCK, encoding="utf-8")
    info = atlas_info("cc200", tmp_path, ["2", "1"])
    assert info.names == ["Right Insular Cortex #2", "Occipital_Mid_L #1"]
    np.testing.assert_allclose(info.coords[1], [-39.6, -85.4, 1.4])
