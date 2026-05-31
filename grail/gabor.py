"""Gabor filter bank and multi-scale decomposition (FFT-accelerated).

Ports of ``gaborFilterBank.m``, ``gaborFeatures.m`` and ``gabor_decomposition.m``
(Haghighat's filter-bank formulation, as used verbatim by GRAIL).

Pipeline
--------
1. :func:`gabor_filter_bank` builds a ``(u, v)`` grid of complex ``m x n``
   kernels -- ``u`` scales (frequencies) by ``v`` orientations.
2. :class:`GaborBank` filters an image with every kernel (magnitude response),
   stacks the ``u * v`` planes into a ``(R, C, u*v)`` volume, then normalises
   each plane (divide by its max, clamp to 0.5, scale by 512 -> range [0, 256]).

Two performance ideas from the spec are realised here:

* **Filter-bank caching.** The complex kernels are built once in ``__init__``.
* **FFT-accelerated filtering with a cached kernel spectrum.** For a fixed image
  size the kernels' FFTs are precomputed once (:meth:`GaborBank.prepare`); each
  subsequent decomposition then costs *one* forward FFT of the (newly quantised)
  image plus cheap spectral multiplies, instead of ``u*v`` spatial convolutions.

Correlation vs convolution
---------------------------
MATLAB's ``imfilter`` performs **correlation** with **zero padding**, *not*
convolution. Linear correlation equals convolution with a kernel flipped on both
axes, so the FFT path convolves with the flipped kernel and the spatial
reference path uses :func:`scipy.ndimage.correlate` directly. The two are
asserted equal in the test-suite.

A note on the legacy ``reshape``
--------------------------------
``gabor_decomposition.m`` reshapes a row-major feature vector with a
column-major ``reshape``, which permutes pixels within each plane for
non-square images. Because GRAIL applies the *identical* permutation to both the
reference and candidate volumes, and because entropy / mutual information are
invariant under a shared permutation of paired samples, the permutation cancels
out of every MI value. We therefore keep each plane in natural ``(R, C)`` layout
and skip the scramble -- the metric is unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .config import GrailConfig


def gabor_filter_bank(
    u: int, v: int, m: int = 39, n: int = 39
) -> np.ndarray:
    """Build a ``(u, v, m, n)`` complex Gabor filter bank (``gaborFilterBank.m``).

    Each kernel is a sinusoid modulated by a Gaussian envelope::

        f_u   = f_max / (sqrt(2) ** (i))            # i = 0 .. u-1
        theta = (j / v) * pi                        # j = 0 .. v-1
        g(x,y) = (f_u^2 / (pi * gama * eta))
                 * exp(-(alpha^2 x'^2 + beta^2 y'^2))
                 * exp(1j * 2*pi*f_u * x')

    with ``f_max = 0.25``, ``gama = eta = sqrt(2)``, ``alpha = f_u/gama``,
    ``beta = f_u/eta``, and ``(x', y')`` the coordinates rotated by ``theta``
    about the kernel centre ``((m+1)/2, (n+1)/2)``.

    Parameters
    ----------
    u, v:
        Number of scales (frequencies) and orientations.
    m, n:
        Kernel height and width (odd; default 39 x 39).

    Returns
    -------
    np.ndarray
        Complex array of shape ``(u, v, m, n)``.
    """
    f_max = 0.25
    gama = np.sqrt(2.0)
    eta = np.sqrt(2.0)

    # MATLAB uses 1-based pixel coordinates 1..m, 1..n with centre (m+1)/2.
    x = np.arange(1, m + 1, dtype=float)[:, None]   # rows
    y = np.arange(1, n + 1, dtype=float)[None, :]   # cols
    xc = x - (m + 1) / 2.0
    yc = y - (n + 1) / 2.0

    bank = np.empty((u, v, m, n), dtype=np.complex128)
    for i in range(u):
        f_u = f_max / (np.sqrt(2.0) ** i)
        alpha = f_u / gama
        beta = f_u / eta
        amp = (f_u ** 2) / (np.pi * gama * eta)
        for j in range(v):
            theta = (j / v) * np.pi
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            xp = xc * cos_t + yc * sin_t
            yp = -xc * sin_t + yc * cos_t
            envelope = np.exp(-((alpha ** 2) * xp ** 2 + (beta ** 2) * yp ** 2))
            carrier = np.exp(1j * 2.0 * np.pi * f_u * xp)
            bank[i, j] = amp * envelope * carrier
    return bank


def _normalise_planes(volume: np.ndarray) -> np.ndarray:
    """Apply the ``gabor_decomposition.m`` per-plane normalisation *in place*.

    For each plane: divide by its own maximum (-> [0, 1]), clamp to 0.5, then
    scale by 512 so the active range becomes [0, 256]. A wholly-zero plane stays
    zero (the MATLAB ``0/0 -> NaN`` is avoided as a harmless, more robust
    deviation; such planes carry no information anyway).

    The input array is mutated and returned (no copy) -- callers pass a freshly
    built magnitude volume, so operating in place avoids a large duplicate
    allocation on multi-megapixel images.
    """
    out = volume  # operate in place; caller owns a fresh array
    k_planes = out.shape[2]
    for k in range(k_planes):
        plane = out[:, :, k]
        peak = plane.max()
        if peak > 0:
            plane /= peak
    np.minimum(out, 0.5, out=out)
    out *= 512.0
    return out


class GaborBank:
    """Cached Gabor filter bank with spatial and FFT decomposition paths.

    The bank's complex kernels are built once. The FFT path additionally caches,
    per image shape, the (flipped) kernels' spectra so that repeated
    decompositions during the GRAIL search only pay for the image transform.

    Parameters
    ----------
    config:
        :class:`grail.config.GrailConfig` controlling ``u``, ``v``,
        ``filter_size`` and ``use_fft``.
    """

    def __init__(self, config: GrailConfig):
        self.config = config
        self.u = config.u
        self.v = config.v
        self.size = config.filter_size
        # Working dtypes: single precision roughly halves the persistent kernel
        # cache and the feature volumes, letting full-resolution mammograms fit
        # in a few GB of RAM.
        self._spec_dtype = np.complex64 if config.use_float32 else np.complex128
        self._real_dtype = np.float32 if config.use_float32 else np.float64
        self.kernels = gabor_filter_bank(self.u, self.v, self.size, self.size)
        # Flatten the (u, v) grid to a list of u*v kernels (scale-major order),
        # matching the plane order used everywhere downstream.
        self._flat = [
            self.kernels[i, j]
            for i in range(self.u)
            for j in range(self.v)
        ]
        # FFT cache, keyed by image shape.
        self._fft_shape: tuple[int, int] | None = None
        self._full_shape: tuple[int, int] | None = None
        self._ker_re_fft: list[np.ndarray] | None = None
        self._ker_im_fft: list[np.ndarray] | None = None

    # -- FFT preparation --------------------------------------------------

    def prepare(self, image_shape: tuple[int, int]) -> None:
        """Precompute and cache the kernel spectra for a given image shape.

        Linear (zero-padded) correlation of an ``R x C`` image with an
        ``m x n`` kernel produces an ``(R+m-1) x (C+n-1)`` full result; we pad
        the FFTs to that size to avoid circular wrap-around, then later crop the
        centred ``R x C`` "same" region. Correlation is realised as convolution
        with the axis-flipped kernel, so the real and imaginary kernel parts are
        flipped before transforming.
        """
        r, c = image_shape
        m = n = self.size
        full = (r + m - 1, c + n - 1)
        if self._fft_shape == full:
            return  # already prepared for this size
        self._full_shape = full
        self._fft_shape = full
        self._ker_re_fft = []
        self._ker_im_fft = []
        for kernel in self._flat:
            flipped = kernel[::-1, ::-1]
            self._ker_re_fft.append(np.fft.rfft2(flipped.real, s=full).astype(self._spec_dtype))
            self._ker_im_fft.append(np.fft.rfft2(flipped.imag, s=full).astype(self._spec_dtype))

    @staticmethod
    def _centre_crop(full_img: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
        """Crop a 'full' convolution result to the centred 'same' region."""
        r_out, c_out = out_shape
        r_full, c_full = full_img.shape
        r0 = (r_full - r_out) // 2
        c0 = (c_full - c_out) // 2
        return full_img[r0:r0 + r_out, c0:c0 + c_out]

    # -- decomposition paths ----------------------------------------------

    def _magnitudes_spatial(self, image: np.ndarray) -> np.ndarray:
        """Stack of Gabor magnitude planes via direct spatial correlation.

        ``imfilter(img, K)`` with complex ``K`` equals
        ``correlate(img, Re K) + 1j * correlate(img, Im K)``; the magnitude is
        then ``hypot`` of the two real correlations. ``mode='constant'`` gives
        the zero padding ``imfilter`` uses by default.
        """
        img = np.asarray(image, dtype=float)
        r, c = img.shape
        out = np.empty((r, c, len(self._flat)), dtype=self._real_dtype)
        for k, kernel in enumerate(self._flat):
            re = ndimage.correlate(img, kernel.real, mode="constant", cval=0.0)
            im = ndimage.correlate(img, kernel.imag, mode="constant", cval=0.0)
            out[:, :, k] = np.hypot(re, im)
        return out

    def _magnitudes_fft(self, image: np.ndarray) -> np.ndarray:
        """Stack of Gabor magnitude planes via cached-spectrum FFT filtering."""
        img = np.asarray(image, dtype=float)
        if self._fft_shape is None or self._full_shape is None:
            self.prepare(img.shape)
        assert self._ker_re_fft is not None and self._ker_im_fft is not None

        # Transform the (newly quantised) image once; cast to the working
        # spectrum dtype so single-precision runs keep the multiply cheap.
        img_fft = np.fft.rfft2(img, s=self._fft_shape).astype(self._spec_dtype)
        out_shape = img.shape
        r, c = out_shape
        out = np.empty((r, c, len(self._ker_re_fft)), dtype=self._real_dtype)
        for k, (kre, kim) in enumerate(zip(self._ker_re_fft, self._ker_im_fft)):
            re_full = np.fft.irfft2(img_fft * kre, s=self._full_shape)
            im_full = np.fft.irfft2(img_fft * kim, s=self._full_shape)
            re = self._centre_crop(re_full, out_shape)
            im = self._centre_crop(im_full, out_shape)
            out[:, :, k] = np.hypot(re, im)
            del re_full, im_full, re, im  # free per-kernel temporaries promptly
        return out

    def decompose(self, image: np.ndarray, use_fft: bool | None = None) -> np.ndarray:
        """Return the normalised ``(R, C, u*v)`` Gabor feature volume.

        Parameters
        ----------
        image:
            2-D intensity image.
        use_fft:
            Override the config default for this call (handy for testing the two
            paths against each other). ``None`` -> use ``config.use_fft``.

        Returns
        -------
        np.ndarray
            ``(R, C, u*v)`` float volume, each plane normalised to ``[0, 256]``.
        """
        flag = self.config.use_fft if use_fft is None else use_fft
        mags = self._magnitudes_fft(image) if flag else self._magnitudes_spatial(image)
        return _normalise_planes(mags)


def gabor_decomposition(
    image: np.ndarray, config: GrailConfig | None = None
) -> np.ndarray:
    """Convenience wrapper: build a one-off bank and decompose ``image``.

    For repeated use inside the GRAIL search prefer constructing a
    :class:`GaborBank` once and reusing it; this helper exists for tests and
    simple scripts.

    Parameters
    ----------
    image:
        2-D intensity image.
    config:
        Optional :class:`grail.config.GrailConfig`; defaults are used otherwise.

    Returns
    -------
    np.ndarray
        ``(R, C, u*v)`` normalised feature volume.
    """
    cfg = config or GrailConfig()
    return GaborBank(cfg).decompose(image)
