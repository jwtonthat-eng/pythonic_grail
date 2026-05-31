"""Configuration for the GRAIL intensity-windowing algorithm.

A single immutable-ish dataclass carries every tunable parameter through the
pipeline so that no function needs hidden globals (the original MATLAB code
hard-coded several of these inside ``gabor_decomposition.m`` and ``grail.m``).

Parameter naming follows the paper (Albiol, Corbi & Albiol, *Medical Physics*,
2017) and the legacy code:

* ``u`` -- number of Gabor *scales* / frequencies (``M`` in the paper, default 3:
  f_m in {1/4, sqrt(2)/8, 1/8}).
* ``v`` -- number of Gabor *orientations* (``N`` in the paper, default 6:
  theta in {0, pi/6, pi/3, pi/2, 2pi/3, 5pi/6}).
* ``delta0`` -- initial coordinate-descent search span (Delta in Fig. 4).
* ``kmax`` -- number of multi-resolution iterations (``K`` in Fig. 4).
* ``scale`` -- optional pre-resize factor for speed (1.0 == no resize == the
  numerically exact path).
* ``filter_size`` -- spatial side length of each (square, odd) Gabor kernel.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GrailConfig:
    """Bundle of GRAIL parameters.

    Attributes
    ----------
    u, v:
        Number of Gabor scales (frequencies) and orientations. The legacy
        defaults are ``u=3``, ``v=6``.
    delta0:
        Initial intensity search span for the coordinate descent.
    kmax:
        Maximum number of hierarchical refinement iterations.
    scale:
        Image rescale factor applied before processing (``skimage`` bicubic
        anti-aliased). ``1.0`` bypasses resizing entirely and is the only
        bit-stable path relative to the MATLAB reference.
    filter_size:
        Side length (in pixels) of each square Gabor kernel. Must be odd so the
        kernel has a well-defined centre. The legacy code fixes this at 39.
    n_bins:
        Number of intensity bins used by the entropy / joint-entropy estimators.
        The Gabor feature planes are normalised to the range [0, 256], so 257
        integer bins (0..256 inclusive) cover the active range exactly. The
        legacy code wastefully allocated 65 537 bins (``hist(v, 0:2^16)``); the
        empty tail contributes only an ``eps``-level baseline that is far below
        the search step resolution, so trimming it is a free speed-up.
    use_fft:
        If ``True`` (default), the Gabor decomposition uses FFT-accelerated
        filtering with a cached kernel spectrum. If ``False``, it falls back to
        direct spatial correlation (``scipy.ndimage.correlate``) -- slower, but
        used as the correctness oracle in the test-suite.
    use_float32:
        If ``True``, the cached kernel spectra and the feature volumes are stored
        in single precision (``complex64`` / ``float32``), roughly halving peak
        RAM. This lets large (multi-megapixel) mammograms be processed at full
        resolution within a few GB. Accuracy drift versus the ``float64`` default
        is tiny (sub-0.5 on the 0..256 feature scale) and far below the search
        step resolution. Defaults to ``False`` (full double precision).
    n_jobs:
        Number of worker processes for the candidate sweep (wired up in the
        search phase). ``1`` means serial.
    apply_rescale:
        If ``True``, apply the DICOM rescale slope / intercept when loading.
        Defaults to ``False`` to match the legacy code, which operates on raw
        stored pixel values.
    """

    u: int = 3
    v: int = 6
    delta0: int = 300
    kmax: int = 3
    scale: float = 1.0
    filter_size: int = 39
    n_bins: int = 257
    use_fft: bool = True
    use_float32: bool = False
    n_jobs: int = 1
    apply_rescale: bool = False

    def __post_init__(self) -> None:
        if self.u < 1 or self.v < 1:
            raise ValueError("u and v must be >= 1")
        if self.filter_size % 2 == 0:
            raise ValueError("filter_size must be odd so the kernel has a centre")
        if self.delta0 < 1:
            raise ValueError("delta0 must be a positive integer span")
        if self.kmax < 1:
            raise ValueError("kmax must be >= 1")
        if self.n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        if self.scale <= 0:
            raise ValueError("scale must be positive")


def window_level(a: float, b: float) -> float:
    """Return the Window Level ``WL = (b - a) / 2`` derived from limits a, b."""
    return (b - a) / 2.0


def window_width(a: float, b: float) -> float:
    """Return the Window Width ``WW = b - a`` derived from limits a, b."""
    return b - a
