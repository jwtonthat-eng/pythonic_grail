"""Fast, histogram-only intensity windowing via rate-distortion (Tier 4).

This is a cheap alternative to the full GRAIL coordinate-descent search,
motivated by an observation about GRAIL's own math: because the Gabor magnitude
planes are normalised per-plane (divide by max) and the windowing map is affine
on the in-window pixels, GRAIL's perceptual MI score is, to first order,
*invariant* to the window except for two effects:

1. **clipping** -- pixels pushed below ``a`` or above ``b`` lose their structure;
2. **quantization** -- a wider window means a coarser 8-bit step inside it.

That is exactly a rate-distortion trade-off, and it can be optimised directly on
the intensity histogram in closed form -- no Gabor filtering, no iterative search,
no FFT. We model the displayed image as a uniform 256-level quantizer over
``[a, b]`` with clipping outside, and choose ``(a, b)`` to minimise the expected
squared reconstruction error in the original intensity domain::

    D(a, b) =  sum_{i<a} n(i) (a - i)^2          # clip below
             + sum_{i>b} n(i) (i - b)^2          # clip above
             + ((b - a)/255)^2 / 12 * N_inside   # uniform-quantizer MSE

where ``n(i)`` is the (optionally gradient-weighted) histogram count at intensity
``i`` and ``N_inside`` is the number of pixels with ``a <= i <= b``.

The clipping sums are evaluated in O(1) per ``(a, b)`` from prefix sums of
``n``, ``i*n`` and ``i^2*n``, so the whole optimisation is O(L^2) over the ``L``
intensity levels (a few hundred microseconds-to-milliseconds for 12-bit data),
independent of image size beyond the single histogram pass.

Two variants are provided via ``weighted``:

* ``weighted=False`` -- ordinary pixel-count histogram (pure rate-distortion).
* ``weighted=True``  -- each pixel contributes its local gradient magnitude,
  biasing the window to preserve intensities where image *structure* lives. This
  recovers some of GRAIL's perceptual character for one extra O(N) pass.
"""

from __future__ import annotations

import numpy as np

from .quantize import round_half_up

_MAXVAL = 255.0
_QUANT_DENOM = (_MAXVAL ** 2) * 12.0  # ((b-a)/255)^2 / 12  ->  (b-a)^2 / _QUANT_DENOM


def _weighted_histogram(image: np.ndarray, weighted: bool) -> tuple[np.ndarray, int]:
    """Build the (optionally gradient-weighted) integer intensity histogram."""
    img = np.asarray(image, dtype=float)
    levels = int(round(float(img.max()))) + 1
    idx = np.clip(round_half_up(img).astype(np.int64), 0, levels - 1).ravel()

    if weighted:
        gy, gx = np.gradient(img)
        # Gradient magnitude as the per-pixel weight, plus a tiny baseline so a
        # perfectly flat region still registers (and to avoid an all-zero hist).
        w = np.hypot(gx, gy).ravel() + 1e-6
        hist = np.bincount(idx, weights=w, minlength=levels)
    else:
        hist = np.bincount(idx, minlength=levels).astype(float)
    return hist, levels


def rate_distortion_window(
    image: np.ndarray, weighted: bool = False
) -> tuple[float, float]:
    """Return the rate-distortion-optimal 8-bit window ``(a, b)``.

    Parameters
    ----------
    image:
        2-D intensity image (any real dtype).
    weighted:
        If ``True``, weight the histogram by local gradient magnitude
        (perceptual variant). If ``False``, use raw pixel counts (pure
        rate-distortion).

    Returns
    -------
    (a, b):
        Optimal lower and upper window limits (floats; integer intensity levels).
        Derive ``WL``/``WW`` with :func:`grail.config.window_level` /
        :func:`grail.config.window_width`.

    Notes
    -----
    Solved in closed form on the histogram: for every candidate lower edge ``a``
    the objective is evaluated against all upper edges ``b > a`` simultaneously
    via prefix sums, and the global minimum over the ``(a, b)`` grid is returned.
    """
    hist, levels = _weighted_histogram(image, weighted)
    if levels < 2:
        return 0.0, 1.0

    lv = np.arange(levels, dtype=float)
    total = hist.sum()

    # Inclusive cumulative sums of n, i*n, i^2*n.
    cn = np.cumsum(hist)
    cni = np.cumsum(hist * lv)
    cni2 = np.cumsum(hist * lv * lv)

    # Strictly-below-k sums:  sum_{i<k} (.)
    below_n = cn - hist
    below_in = cni - hist * lv
    below_i2 = cni2 - hist * lv * lv

    # Strictly-above-k sums:  sum_{i>k} (.)
    above_n = total - cn
    above_in = cni[-1] - cni
    above_i2 = cni2[-1] - cni2

    # Distortion contributed by clipping, as a function of the edge value.
    clip_below = lv ** 2 * below_n - 2.0 * lv * below_in + below_i2       # at a
    clip_above = above_i2 - 2.0 * lv * above_in + lv ** 2 * above_n       # at b

    best_d = np.inf
    best_a = 0.0
    best_b = float(levels - 1)

    # For each lower edge a, vectorise the objective over all upper edges b > a.
    b_all = lv
    for a in range(levels - 1):
        b = b_all[a + 1:]
        inside = total - below_n[a] - above_n[a + 1:]
        quant = (b - a) ** 2 / _QUANT_DENOM * inside
        d = clip_below[a] + clip_above[a + 1:] + quant
        j = int(np.argmin(d))
        if d[j] < best_d:
            best_d = float(d[j])
            best_a = float(a)
            best_b = float(a + 1 + j)

    return best_a, best_b
