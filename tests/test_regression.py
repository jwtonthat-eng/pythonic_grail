"""End-to-end search tests (Phases 3 & 4).

These cover the coordinate-descent machinery and the public ``grail`` API on
controlled synthetic images. A real-data regression harness against the paper's
``observers.tsv`` ground truth is provided too, but is skipped unless a data
directory is supplied via the ``GRAIL_TEST_DATA`` environment variable (the
mammograms themselves are not redistributed with this repo).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pytest

from grail.config import GrailConfig, window_level, window_width
from grail.gabor import GaborBank
from grail.search import (
    _colon,
    grail,
    make_steps,
    sweep_left_edge,
    sweep_right_edge,
)


# --- make_steps & _colon ------------------------------------------------

def test_make_steps_default_schedule():
    assert make_steps(300, 3) == [300.0, 30.0, 3.0]


def test_make_steps_stops_on_non_integer():
    # 300 -> 30 -> 3 -> 0.3 (non-integer) stops, so kmax=5 still yields 3 steps.
    assert make_steps(300, 5) == [300.0, 30.0, 3.0]


def test_make_steps_single_step():
    assert make_steps(300, 1) == [300.0]


def test_colon_ascending_inclusive():
    np.testing.assert_array_equal(_colon(0, 3, 9), np.array([0, 3, 6, 9], float))


def test_colon_descending_inclusive():
    np.testing.assert_array_equal(_colon(9, -3, 0), np.array([9, 6, 3, 0], float))


def test_colon_degenerate_returns_single_point():
    np.testing.assert_array_equal(_colon(5, -3, 9), np.array([5.0]))


# --- synthetic image fixture -------------------------------------------

@pytest.fixture(scope="module")
def synthetic_image() -> np.ndarray:
    """A small synthetic '12-bit' image: structure concentrated in a mid band."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:96, 0:96]
    base = 1500 + 900 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
    img = (base + rng.normal(0, 120, size=(96, 96))).clip(0, 4095)
    return img.astype(float)


@pytest.fixture(scope="module")
def fast_config() -> GrailConfig:
    # Smaller bank + span keeps the end-to-end test quick while exercising all
    # the search machinery.
    return GrailConfig(u=2, v=3, delta0=300, kmax=2, filter_size=39, use_fft=True)


# --- end-to-end grail() -------------------------------------------------

def test_grail_returns_valid_ordered_window(synthetic_image, fast_config):
    a, b = grail(synthetic_image, fast_config)
    assert a < b
    # The bracket narrowing (amin = max(best_a - st, 0)) can legitimately push
    # 'a' below the image minimum, exactly as the MATLAB reference does; the
    # hard invariants are a >= 0 and b <= image max.
    assert a >= 0
    assert b <= synthetic_image.max()
    assert window_width(a, b) > 0
    assert window_level(a, b) == pytest.approx((b - a) / 2)


def test_grail_is_deterministic(synthetic_image, fast_config):
    assert grail(synthetic_image, fast_config) == grail(synthetic_image, fast_config)


def test_grail_default_config_runs(synthetic_image):
    # Exercise the legacy default parameters (u=3, v=6, kmax=3) end to end.
    a, b = grail(synthetic_image, GrailConfig(u=3, v=6, kmax=2))
    assert a < b


# --- sweep mechanics ----------------------------------------------------

def test_right_then_left_sweep_grid_and_argmax(synthetic_image, fast_config):
    bank = GaborBank(fast_config)
    bank.prepare(synthetic_image.shape)
    ref = bank.decompose(synthetic_image)

    img_max = float(synthetic_image.max())
    img_mean = float(np.floor(synthetic_image.mean() + 0.5))
    img_min = float(synthetic_image.min())

    mis_b, grid_b = sweep_right_edge(bank, ref, synthetic_image, 300,
                                     img_max, img_mean, img_min)
    assert grid_b[0] == pytest.approx(img_max)        # descends from bmax
    assert np.all(np.diff(grid_b) < 0)
    best_b = float(grid_b[int(np.argmax(mis_b))])

    mis_a, grid_a = sweep_left_edge(bank, ref, synthetic_image, 300,
                                    img_mean, img_min, best_b)
    assert grid_a[0] == pytest.approx(img_min)        # ascends from amin
    assert np.all(np.diff(grid_a) > 0)
    assert np.isfinite(mis_a).any()


def test_inverted_window_scores_neg_inf(synthetic_image, fast_config):
    from grail.search import _mi_for_window
    bank = GaborBank(fast_config)
    bank.prepare(synthetic_image.shape)
    ref = bank.decompose(synthetic_image)
    # b <= a is degenerate and must be rejected.
    assert _mi_for_window(bank, ref, synthetic_image, 1000, 1000, 257) == float("-inf")
    assert _mi_for_window(bank, ref, synthetic_image, 1000, 500, 257) == float("-inf")


# --- parallel == serial -------------------------------------------------

def test_parallel_sweep_matches_serial(synthetic_image):
    joblib = pytest.importorskip("joblib")  # noqa: F841
    serial = grail(synthetic_image, GrailConfig(u=2, v=3, kmax=2, n_jobs=1))
    parallel = grail(synthetic_image, GrailConfig(u=2, v=3, kmax=2, n_jobs=4))
    assert serial == parallel


# --- optional real-data regression against observers.tsv ----------------

def _load_observer_truth(tsv_path: Path) -> list[tuple[str, float, float]]:
    rows = []
    with open(tsv_path, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append((row["Image"], float(row["GRAIL min"]), float(row["GRAIL max"])))
    return rows


DATA_DIR = Path(__file__).parent / "data"
FIXTURE = DATA_DIR / "sample_mammogram_small.dcm"


@pytest.mark.skipif(not FIXTURE.exists(), reason="DICOM fixture not present")
def test_real_dicom_fixture_end_to_end():
    """Run the full pipeline on a real (de-identified, downsampled) DICOM.

    Exercises the pydicom loader + Gabor + search on genuine mammographic
    pixels, not a phantom. The fixture is a ~256 px, metadata-stripped crop of an
    anonymized clinical image. We assert the algorithm converges to a sane,
    ordered window rather than a fixed value (resolution-dependent).
    """
    from grail.io import load_image

    image = load_image(FIXTURE)
    assert image.ndim == 2 and image.size > 0

    a, b = grail(image, GrailConfig(u=2, v=3, kmax=2, use_float32=True))
    assert a < b
    assert a >= 0
    assert b <= image.max()
    # The lower edge sits at/near the dark background for a mammogram.
    assert a <= image.mean()


@pytest.mark.skipif(
    "GRAIL_TEST_DATA" not in os.environ,
    reason="set GRAIL_TEST_DATA to a folder with the mammograms + observers.tsv",
)
def test_regression_against_observers_tsv():
    """Compare grail() output to the published GRAIL min/max for real images.

    Tolerance is the smallest search step (3 intensity units) plus a margin,
    since resize/interpolation/rounding differ from the MATLAB reference.
    """
    from grail.io import load_image

    data_dir = Path(os.environ["GRAIL_TEST_DATA"])
    truth = _load_observer_truth(data_dir / "observers.tsv")
    tol = 8.0  # intensity units

    checked = 0
    for image_name, gmin, gmax in truth:
        img_path = data_dir / image_name
        if not img_path.exists():
            continue
        a, b = grail(load_image(img_path), GrailConfig())
        assert abs(a - gmin) <= tol, f"{image_name}: a={a} vs {gmin}"
        assert abs(b - gmax) <= tol, f"{image_name}: b={b} vs {gmax}"
        checked += 1

    if checked == 0:
        pytest.skip("no images from observers.tsv were found in GRAIL_TEST_DATA")
