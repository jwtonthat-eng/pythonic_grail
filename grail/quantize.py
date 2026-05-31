"""8-bit intensity windowing (the ``quantify8bits.m`` port).

Given a high-dynamic-range image and a window ``[a, b]``, this simulates how the
image would look after being mapped to 8 bits and then *displayed back* in the
original intensity scale. The return value is therefore a float image living in
the original ``[min, max]`` range, not a ``uint8`` -- exactly as the legacy code
produced (so the downstream Gabor stage sees comparable magnitudes).
"""

from __future__ import annotations

import numpy as np


def round_half_up(x: np.ndarray | float) -> np.ndarray:
    """Round half *away from zero* for non-negative inputs (MATLAB semantics).

    NumPy's :func:`numpy.round` uses banker's rounding (round-half-to-even),
    which disagrees with MATLAB's ``round`` on exact ``.5`` ties. GRAIL feeds
    these rounded values straight into histogram bins, so the tie-break rule can
    nudge a pixel into a neighbouring bin. For the non-negative magnitudes used
    throughout GRAIL, ``floor(x + 0.5)`` reproduces MATLAB exactly.

    Parameters
    ----------
    x:
        Scalar or array of (typically non-negative) values.

    Returns
    -------
    Same shape as ``x``, rounded half-up.
    """
    return np.floor(np.asarray(x, dtype=float) + 0.5)


def quantize_8bit(image: np.ndarray, a: float, b: float) -> np.ndarray:
    """Map ``image`` through an 8-bit window ``[a, b]`` and back to source scale.

    Port of ``quantify8bits.m``::

        maxval = 255
        M = max(image(:));  m = min(image(:))
        im8 = min(max(round((image - a)/(b - a) * maxval), 0), maxval)
        im8 = im8/255 * (M - m) + m

    The first line linearly maps intensities in ``[a, b]`` onto the integer
    range ``0..255`` (clipping outside), i.e. the 8-bit display quantisation.
    The second line stretches that 8-bit ramp back across the *original* dynamic
    range ``[m, M]`` so the result is directly comparable, magnitude-wise, to the
    un-quantised image when both are Gabor-filtered.

    Parameters
    ----------
    image:
        2-D array of source intensities (any real dtype).
    a, b:
        Lower and upper window limits. Must satisfy ``b != a``.

    Returns
    -------
    float64 array, same shape as ``image``, valued in ``[m, M]``.

    Notes
    -----
    * Uses :func:`round_half_up` to match MATLAB's rounding on ``.5`` ties.
    * The hard-coded ``/255`` (rather than ``/maxval``) is faithfully reproduced
      from the original; with ``maxval == 255`` the two are identical.
    """
    if b == a:
        raise ValueError("window limits a and b must differ (got a == b)")

    image = np.asarray(image, dtype=float)
    maxval = 255.0
    m = float(image.min())
    big_m = float(image.max())

    ramp = round_half_up((image - a) / (b - a) * maxval)
    ramp = np.clip(ramp, 0.0, maxval)
    im8 = ramp / 255.0 * (big_m - m) + m
    return im8
