"""Unit tests for the rate-distortion windowing (Tier 4, grail/fast.py)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from grail.config import window_width
from grail.fast import rate_distortion_window


def test_returns_ordered_valid_window():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 4096, size=(128, 128)).astype(float)
    a, b = rate_distortion_window(img)
    assert a < b
    assert a >= 0
    assert b <= img.max()
    assert window_width(a, b) > 0


def test_pins_low_edge_to_background_spike():
    # Mammogram-like: a huge background spike at 0 plus a tissue lobe near 2000.
    rng = np.random.default_rng(1)
    bg = np.zeros(40000)
    tissue = rng.normal(2000, 250, size=8000).clip(0, 4095)
    img = np.concatenate([bg, tissue]).reshape(240, 200)
    a, b = rate_distortion_window(img)
    # The background spike makes clipping it expensive, so a stays near 0,
    # while b sits up in the tissue range.
    assert a <= 5
    assert 1500 <= b <= 3000


def test_deterministic():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 4096, size=(96, 96)).astype(float)
    assert rate_distortion_window(img) == rate_distortion_window(img)


def test_weighted_variant_runs_and_is_valid():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 4096, size=(96, 96)).astype(float)
    a, b = rate_distortion_window(img, weighted=True)
    assert a < b
    assert a >= 0 and b <= img.max()


def test_constant_image_is_handled():
    img = np.full((32, 32), 7.0)
    a, b = rate_distortion_window(img)
    assert a < b  # degenerate but still ordered


def test_is_fast():
    # Histogram-only: should be well under a second even at 1k x 1k.
    rng = np.random.default_rng(4)
    img = rng.integers(0, 4096, size=(1024, 1024)).astype(float)
    t0 = time.perf_counter()
    rate_distortion_window(img)
    assert time.perf_counter() - t0 < 2.0
