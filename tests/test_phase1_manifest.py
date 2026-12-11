"""Phase 1 unit tests for data/manifest.csv and experiments/build_manifest.py."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
DATASET_ROOT = ROOT / "HSS-IAD" / "HSS-IAD"


@pytest.fixture(scope="module")
def manifest_df() -> pd.DataFrame:
    assert MANIFEST_PATH.is_file(), f"Missing manifest at {MANIFEST_PATH}"
    return pd.read_csv(MANIFEST_PATH, keep_default_na=False)


def test_required_columns_and_row_count(manifest_df: pd.DataFrame) -> None:
    expected_cols = [
        "category",
        "kind",
        "origin",
        "label",
        "split",
        "image_path",
        "mask_path",
        "fg_mask_path",
        "width",
        "height",
        "defect_area_frac",
        "dup_group",
    ]
    for col in expected_cols:
        assert col in manifest_df.columns
    assert set(manifest_df.columns) <= set(expected_cols + ["fold"])
    assert len(manifest_df) == 12075


def test_no_duplicate_image_paths(manifest_df: pd.DataFrame) -> None:
    assert manifest_df["image_path"].is_unique
    assert not manifest_df["image_path"].str.contains("__MACOSX|\\.DS_Store|/\\._").any()


def test_every_defective_has_valid_mask(manifest_df: pd.DataFrame) -> None:
    defective = manifest_df[manifest_df["label"] == "defective"]
    assert len(defective) == 1562
    assert (defective["mask_path"] != "").all()
    assert (defective["defect_area_frac"] > 0).all()

    good = manifest_df[manifest_df["label"] == "good"]
    assert (good["mask_path"] == "").all()


def test_mask_and_image_sizes_match_sample(manifest_df: pd.DataFrame) -> None:
    if not DATASET_ROOT.is_dir():
        pytest.skip("Raw HSS-IAD dataset folder not present")
    defective = manifest_df[manifest_df["label"] == "defective"]
    # Spot check 5 samples per category (all 7 categories)
    for _, sub in defective.groupby("category"):
        for _, row in sub.head(5).iterrows():
            with Image.open(DATASET_ROOT / row["image_path"]) as im:
                iw, ih = im.size
            with Image.open(DATASET_ROOT / row["mask_path"]) as mim:
                mw, mh = mim.size
            assert (iw, ih) == (int(row["width"]), int(row["height"]))
            assert (mw, mh) == (iw, ih)


def test_no_dup_group_spans_multiple_splits(manifest_df: pd.DataFrame) -> None:
    splits_per_group = manifest_df.groupby("dup_group")["split"].nunique()
    assert (splits_per_group == 1).all(), "Near-duplicate group leaked across splits!"


def test_train_contains_only_good_images(manifest_df: pd.DataFrame) -> None:
    train_df = manifest_df[manifest_df["split"] == "train"]
    assert (train_df["label"] == "good").all()


def test_textures_have_no_fg_masks(manifest_df: pd.DataFrame) -> None:
    textures = manifest_df[manifest_df["kind"] == "texture"]
    assert (textures["fg_mask_path"] == "").all()


def test_reproducibility_with_same_seed(tmp_path: Path) -> None:
    if not DATASET_ROOT.is_dir():
        pytest.skip("Raw HSS-IAD dataset folder not present")
    out_dir = tmp_path / "data"
    rep_dir = tmp_path / "reports"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / "build_manifest.py"),
            "--dataset-root",
            str(ROOT / "HSS-IAD"),
            "--output-dir",
            str(out_dir),
            "--reports-dir",
            str(rep_dir),
            "--seed",
            "42",
            "--hash-threshold",
            "4",
        ],
        check=True,
    )
    orig_df = pd.read_csv(MANIFEST_PATH, keep_default_na=False).drop(columns=["fold"], errors="ignore")
    new_df = pd.read_csv(out_dir / "manifest.csv", keep_default_na=False).drop(
        columns=["fold"], errors="ignore"
    )
    pd.testing.assert_frame_equal(orig_df, new_df)
