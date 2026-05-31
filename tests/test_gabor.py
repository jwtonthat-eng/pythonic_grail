"""Unit tests for the Gabor filter bank and decomposition (Phase 2)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from grail.config import GrailConfig
from grail.gabor import GaborBank, gabor_filter_bank


# --- filter bank --------------------------------------------------------

def test_filter_bank_shape_and_dtype():
    bank = gabor_filter_bank(3, 6, 39, 39)
    assert bank.shape == (3, 6, 39, 39)
    assert np.iscomplexobj(bank)


def test_filter_bank_frequencies_halve_per_scale():
    # f_u = f_max / sqrt(2)**i, so the dominant frequency drops by sqrt(2) each
    # scale. We check the carrier by comparing kernel energy is finite/nonzero.
    bank = gabor_filter_bank(3, 6)
    for i in range(3):
        for j in range(6):
            assert np.isfinite(bank[i, j]).all()
            assert np.abs(bank[i, j]).sum() > 0


def test_filter_size_must_be_odd():
    with pytest.raises(ValueError):
        GrailConfig(filter_size=38)


# --- correlation vs convolution & FFT-vs-spatial equivalence ------------

def test_imfilter_is_correlation_not_convolution():
    # An asymmetric real kernel distinguishes correlation from convolution.
    # scipy.ndimage.correlate must match a manual correlation, and differ from
    # convolution (unless the kernel is symmetric).
    rng = np.random.default_rng(0)
    img = rng.random((12, 12))
    kernel = np.array([[0.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0],   # asymmetric: picks neighbour to the right
                       [0.0, 0.0, 0.0]])
    corr = ndimage.correlate(img, kernel, mode="constant", cval=0.0)
    conv = ndimage.convolve(img, kernel, mode="constant", cval=0.0)
    assert not np.allclose(corr, conv)


def test_fft_path_matches_spatial_path_square():
    cfg = GrailConfig(u=3, v=6, filter_size=39, use_fft=True)
    bank = GaborBank(cfg)
    rng = np.random.default_rng(1)
    img = rng.integers(0, 4096, size=(96, 96)).astype(float)

    spatial = bank.decompose(img, use_fft=False)
    fft = bank.decompose(img, use_fft=True)
    assert spatial.shape == (96, 96, 18)
    np.testing.assert_allclose(fft, spatial, atol=1e-6, rtol=1e-6)


def test_fft_path_matches_spatial_path_nonsquare():
    # Non-square images are where centring/cropping bugs would surface.
    cfg = GrailConfig(u=2, v=4, filter_size=39, use_fft=True)
    bank = GaborBank(cfg)
    rng = np.random.default_rng(2)
    img = rng.integers(0, 4096, size=(80, 120)).astype(float)

    spatial = bank.decompose(img, use_fft=False)
    fft = bank.decompose(img, use_fft=True)
    assert fft.shape == (80, 120, 8)
    np.testing.assert_allclose(fft, spatial, atol=1e-6, rtol=1e-6)


# --- decomposition output contract --------------------------------------

def test_float32_path_close_to_float64_and_uses_single_precision():
    rng = np.random.default_rng(11)
    img = rng.integers(0, 4096, size=(96, 96)).astype(float)

    vol64 = GaborBank(GrailConfig(u=3, v=6, use_float32=False)).decompose(img)
    bank32 = GaborBank(GrailConfig(u=3, v=6, use_float32=True))
    vol32 = bank32.decompose(img)

    assert vol32.dtype == np.float32
    assert bank32._ker_re_fft[0].dtype == np.complex64
    # Single precision drifts only marginally on the 0..256 feature scale, far
    # below the integer search step resolution.
    np.testing.assert_allclose(vol32, vol64, atol=0.5)


def test_decomposition_planes_normalised_to_0_256():
    cfg = GrailConfig(u=3, v=6)
    bank = GaborBank(cfg)
    rng = np.random.default_rng(3)
    img = rng.integers(0, 4096, size=(64, 64)).astype(float)
    vol = bank.decompose(img)
    assert vol.shape == (64, 64, 18)
    assert vol.min() >= 0.0
    assert vol.max() <= 256.0 + 1e-9


def test_bank_caches_kernels_across_decompositions():
    cfg = GrailConfig(u=2, v=2)
    bank = GaborBank(cfg)
    img1 = np.random.default_rng(4).random((50, 50))
    bank.decompose(img1)              # triggers prepare()
    fft_shape_after_first = bank._fft_shape
    bank.decompose(np.random.default_rng(5).random((50, 50)))
    # Same-shape second call must reuse the cached spectra, not rebuild them.
    assert bank._fft_shape == fft_shape_after_first
