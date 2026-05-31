"""Unit tests for the information-theoretic metrics (Phase 1)."""

from __future__ import annotations

import numpy as np
import pytest

from grail.metrics import EPS, entropy, joint_entropy, mutual_information
from grail.quantize import quantize_8bit, round_half_up


# --- rounding -----------------------------------------------------------

def test_round_half_up_breaks_ties_away_from_zero():
    # NumPy's banker's rounding would give 0, 2, 2, 4 for these; MATLAB-style
    # half-up gives 1, 2, 3, 4.
    got = round_half_up(np.array([0.5, 1.5, 2.5, 3.5]))
    assert np.array_equal(got, np.array([1.0, 2.0, 3.0, 4.0]))


# --- entropy ------------------------------------------------------------

def test_entropy_of_uniform_two_value_plane_is_one_bit():
    # A plane split 50/50 between bins 0 and 1 has entropy ~1 bit. The eps
    # baseline over the remaining empty bins is negligible.
    plane = np.array([[0, 1], [1, 0]], dtype=float)
    h = entropy(plane, n_bins=2)
    assert h == pytest.approx(1.0, abs=1e-9)


def test_entropy_of_constant_plane_is_zero():
    plane = np.full((8, 8), 5.0)
    # With enough bins to contain value 5, a constant plane has ~0 entropy.
    assert entropy(plane, n_bins=257) == pytest.approx(0.0, abs=1e-6)


def test_entropy_averages_over_planes():
    # Two stacked identical planes -> same mean entropy as one plane.
    plane = np.array([[0, 1], [1, 0]], dtype=float)
    vol = np.stack([plane, plane], axis=2)
    assert entropy(vol, n_bins=2) == pytest.approx(entropy(plane, n_bins=2))


# --- joint entropy & MI -------------------------------------------------

def test_mi_of_identical_volumes_equals_entropy():
    # If X == Y then H(X, Y) = H(X), so MI = 2H(X) - H(X) = H(X).
    rng = np.random.default_rng(0)
    plane = rng.integers(0, 50, size=(16, 16)).astype(float)
    h = entropy(plane, n_bins=257)
    mi = mutual_information(plane, plane, n_bins=257)
    assert mi == pytest.approx(h, abs=1e-9)


def test_mi_of_independent_volumes_is_near_zero():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 30, size=(64, 64)).astype(float)
    y = rng.integers(0, 30, size=(64, 64)).astype(float)
    mi = mutual_information(x, y, n_bins=257)
    # Independent signals -> MI close to 0 (small positive finite-sample bias).
    assert abs(mi) < 0.25


def test_mi_invariant_under_shared_permutation():
    # This is the property that lets us drop the legacy reshape scramble:
    # permuting X and Y by the SAME permutation leaves MI unchanged.
    rng = np.random.default_rng(2)
    x = rng.integers(0, 40, size=(20, 20)).astype(float)
    y = (x * 0.7 + rng.integers(0, 10, size=(20, 20))).astype(float)
    mi_ref = mutual_information(x, y, n_bins=257)

    perm = rng.permutation(x.size)
    xp = x.ravel()[perm].reshape(x.shape)
    yp = y.ravel()[perm].reshape(y.shape)
    mi_perm = mutual_information(xp, yp, n_bins=257)

    assert mi_perm == pytest.approx(mi_ref, abs=1e-9)


def test_joint_entropy_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        joint_entropy(np.zeros((4, 4)), np.zeros((4, 5)))


# --- quantize -----------------------------------------------------------

def test_quantize_clips_outside_window():
    img = np.array([[0, 100, 200, 300, 400]], dtype=float)
    out = quantize_8bit(img, a=100, b=300)
    # Below a maps to the min (0), above b to the max (400); both endpoints are
    # present in the source so m=0, M=400.
    assert out[0, 0] == pytest.approx(0.0)     # clipped low
    assert out[0, -1] == pytest.approx(400.0)  # clipped high
    assert 0.0 <= out.min() and out.max() <= 400.0


def test_quantize_rejects_degenerate_window():
    with pytest.raises(ValueError):
        quantize_8bit(np.zeros((3, 3)), a=10, b=10)


def test_eps_is_machine_epsilon():
    assert EPS == np.finfo(float).eps
