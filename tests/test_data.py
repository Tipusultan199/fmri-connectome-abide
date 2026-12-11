from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from abide_connectome.config import DataConfig, SyntheticConfig
from abide_connectome.data import (
    PHENOTYPE_COLUMNS,
    Dataset,
    PackedSeries,
    cache_dir,
    empty_rois,
    institution_of,
    load_dataset,
    make_synthetic,
    normalize_phenotypes,
    quality_control,
    read_1d_header,
    strategy_name,
)


@pytest.mark.parametrize("site, expected", [
    ("UM_1", "UM"), ("UM_2", "UM"), ("LEUVEN_1", "LEUVEN"), ("ucla_2", "UCLA"),
    ("NYU", "NYU"), (" Pitt ", "PITT"),
])
def test_institution_of(site, expected):
    assert institution_of(site) == expected


def _raw_phenotypes():
    return pd.DataFrame({
        "SUB_ID": [50003, 50004, 50005],
        "FILE_ID": ["Pitt_0050003", "Pitt_0050004", "UM_1_0050272"],
        "SITE_ID": ["PITT", "PITT", "UM_1"],
        "DX_GROUP": [1, 2, 1],
        "AGE_AT_SCAN": [24.45, 19.09, 14.2],
        "SEX": [1, 2, 1],
        "FIQ": [124.0, -9999.0, 99.0],
        "func_mean_fd": [0.12, 0.09, 0.2],
    })


def test_normalize_phenotypes():
    out = normalize_phenotypes(_raw_phenotypes())
    assert list(out.columns) == PHENOTYPE_COLUMNS
    assert out["dx"].tolist() == [1, 0, 1]  # DX_GROUP 1 = autism, 2 = control
    assert out["sex"].tolist() == [0.0, 1.0, 0.0]  # SEX 1 = male, 2 = female
    assert np.isnan(out.loc[1, "fiq"])  # -9999 = missing
    assert out["institution"].tolist() == ["PITT", "PITT", "UM"]


def test_normalize_phenotypes_decodes_bytes_and_rejects_bad_labels():
    raw = _raw_phenotypes()
    raw["FILE_ID"] = [v.encode() for v in raw["FILE_ID"]]
    assert normalize_phenotypes(raw)["file_id"].iloc[0] == "Pitt_0050003"
    raw["DX_GROUP"] = [1, 2, 0]
    with pytest.raises(ValueError, match="DX_GROUP"):
        normalize_phenotypes(raw)


def test_strategy_and_cache_names():
    cfg = DataConfig()
    assert strategy_name(cfg) == "filt_noglobal"
    assert cache_dir(cfg).as_posix() == "data/cache/cpac_filt_noglobal_qc"
    cfg = DataConfig(band_pass_filtering=False, global_signal_regression=True,
                     quality_checked=False, n_subjects=20)
    assert strategy_name(cfg) == "nofilt_global"
    assert cache_dir(cfg).name == "cpac_nofilt_global_all_n20"


def test_read_1d_header(tmp_path):
    path = tmp_path / "Pitt_0050003_rois_aal.1D"
    path.write_text("#2001\t#2002\t#9170\n1.0\t2.0\t3.0\n", encoding="utf-8")
    assert read_1d_header(path) == ["2001", "2002", "9170"]
    path.write_text("# Mean_1 Mean_2\n1.0 2.0\n", encoding="utf-8")
    assert read_1d_header(path) == ["1", "2"]
    path.write_text("1.0\t2.0\n", encoding="utf-8")
    assert read_1d_header(path) is None


def test_packed_series_round_trip():
    rng = np.random.default_rng(0)
    series = [rng.normal(size=(n, 4)).astype(np.float32) for n in (5, 9, 7)]
    packed = PackedSeries.from_list(series)
    assert packed.data.shape == (21, 4) and packed.data.dtype == np.float32
    out = packed.take(np.array([2, 0]))
    assert out[0].dtype == np.float64
    np.testing.assert_array_equal(out[0], series[2])
    np.testing.assert_array_equal(out[1], series[0])


def test_synthetic_data_and_quality_control():
    raw = make_synthetic(SyntheticConfig(), ["toy20", "toy30"])
    assert raw.n_subjects == 120
    assert raw.timeseries["toy20"][0].shape[1] == 20
    assert set(raw.institutions) == {"SITE1", "SITE2", "SITE3", "SITE4"}

    clean, report = quality_control(raw, DataConfig(source="synthetic",
                                                    atlases=["toy20", "toy30"]))
    # ROI 1 of toy20 is empty in 10% of subjects -> dropped for everyone;
    # ROI 2 is empty in 2 subjects -> those subjects are excluded from every atlas.
    assert clean.n_subjects == 118
    assert len(clean.roi_labels["toy20"]) == 19 and clean.roi_labels["toy20"][0] == "2"
    assert len(clean.roi_labels["toy30"]) == 30
    assert all(ts.shape[1] == 19 for ts in clean.timeseries["toy20"])
    assert len(clean.timeseries["toy30"]) == 118
    assert clean.coords["toy20"].shape == (19, 3)
    assert report["step"].iloc[-1] == "final" and report["subjects"].iloc[-1] == 118


def test_quality_control_handles_short_scans_and_missing_rois():
    rng = np.random.default_rng(1)
    n = 40
    series = [rng.normal(size=(60, 4)) for _ in range(n)]
    series[1] = series[1][:30]  # too short -> excluded
    series[4][5, 2] = np.nan  # ROI 3 unusable in 1 of 39 subjects -> subject excluded
    for i in range(10, 20):
        series[i][:, 3] = np.nan  # ROI 4 missing in 10 of 39 subjects -> ROI dropped
    pheno = pd.DataFrame({"subject_id": range(n), "file_id": [f"f{i}" for i in range(n)],
                          "site": "A", "institution": "A", "dx": [1, 0] * (n // 2),
                          "age": 10.0, "sex": 0.0, "fiq": 100.0, "mean_fd": 0.1})
    ds = Dataset(pheno, {"atlas": series}, {"atlas": ["1", "2", "3", "4"]})
    clean, report = quality_control(ds, DataConfig(min_timepoints=50))
    assert clean.n_subjects == n - 2
    assert {"f1", "f4"}.isdisjoint(clean.phenotypes["file_id"])
    assert clean.roi_labels["atlas"] == ["1", "2", "3"]
    assert all(np.isfinite(ts).all() and ts.shape == (60, 3) for ts in clean.timeseries["atlas"])
    assert report["rois"].dtype == "Int64"


def test_empty_rois():
    ts = np.column_stack([np.arange(5.0), np.zeros(5), np.r_[1.0, np.nan, 2.0, 3.0, 4.0]])
    assert empty_rois(ts).tolist() == [False, True, True]


def test_load_dataset_synthetic():
    ds, qc = load_dataset(DataConfig(source="synthetic", atlases=["toy30"]))
    assert ds.source == "synthetic"
    assert ds.n_subjects == 118  # flat ROIs are injected into the first atlas
    assert set(ds.y) == {0, 1}
    assert "final" in qc["step"].tolist()
