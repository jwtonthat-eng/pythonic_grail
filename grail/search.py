"""GRAIL coordinate-descent search (the ``grail.m`` port).

This is the orchestration layer that ties the numerical engine (:mod:`metrics`,
:mod:`quantize`) and the signal-processing layer (:mod:`gabor`) into the
hierarchical optimisation of Fig. 4 of the paper.

Algorithm (faithful to ``grail.m``)
-----------------------------------
Initialise the bracket from image statistics::

    bmax = max(I);  bmin = round(mean(I))
    amin = min(I);  amax = round(mean(I))

Then for each step size in ``make_steps(delta0, kmax)`` (e.g. ``[300, 30, 3]``):

1. **Right-edge sweep:** with the lower edge fixed at ``amin``, evaluate every
   ``b`` in ``bmax : -st : bmin`` and keep the ``best_b`` maximising MI.
2. **Left-edge sweep:** with the upper edge fixed at ``best_b``, evaluate every
   ``a`` in ``amin : st : amax`` and keep the ``best_a``.
3. **Narrow** the bracket around the winners and shrink the step::

       amin = max(best_a - st, 0);  amax = best_a + st
       bmin = best_b - st;          bmax = min(best_b + st, max(I))

Performance
-----------
* The Gabor **filter bank is built once** (:class:`grail.gabor.GaborBank`).
* The **reference decomposition** of the original image -- invariant across the
  whole search -- is computed **once** here and reused by every candidate
  evaluation (the legacy code recomputed it inside each edge function).
* Each candidate decomposition uses the FFT path with the cached kernel
  spectrum.
* Candidate windows within a sweep are independent and can be evaluated in
  parallel (``config.n_jobs != 1``) using a *thread* pool, which shares the
  cached bank and reference volume without pickling them.
"""

from __future__ import annotations

import numpy as np

from .config import GrailConfig
from .gabor import GaborBank
from .metrics import mutual_information
from .quantize import quantize_8bit, round_half_up


def make_steps(delta0: float, kmax: int) -> list[float]:
    """Build the multi-resolution step schedule (``makesteps.m``).

    Starts at ``delta0`` and divides by 10 each iteration, stopping early if the
    quotient stops being an integer or after ``kmax`` entries. For the defaults
    ``make_steps(300, 3) == [300, 30, 3]``.

    Parameters
    ----------
    delta0:
        Initial integer span.
    kmax:
        Maximum number of steps.

    Returns
    -------
    list[float]
        Descending step sizes.
    """
    steps = [float(delta0)]
    current = float(delta0)
    for _ in range(kmax - 1):
        current = current / 10.0
        if current % 1 != 0:  # MATLAB: rem(deltacero, 1) ~= 0 -> stop
            break
        steps.append(current)
    return steps


def _colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB ``start:step:stop`` (inclusive) as a NumPy array.

    Handles negative ``step`` (descending ranges). Mirrors MATLAB's element
    count ``floor((stop - start) / step) + 1`` with a tiny epsilon so that exact
    endpoints are not dropped to floating-point error.
    """
    if step == 0:
        raise ValueError("step must be non-zero")
    n = int(np.floor((stop - start) / step + 1e-9))
    if n < 0:
        return np.array([start])  # degenerate bracket: evaluate the single point
    return start + step * np.arange(n + 1, dtype=float)


def _mi_for_window(
    bank: GaborBank,
    ref_vol: np.ndarray,
    image: np.ndarray,
    a: float,
    b: float,
    n_bins: int,
) -> float:
    """MI between the reference volume and the ``[a, b]``-windowed candidate.

    Returns ``-inf`` for a degenerate / inverted window (``b <= a``) so that
    :func:`numpy.argmax` never selects it.
    """
    if b <= a:
        return float("-inf")
    candidate = bank.decompose(quantize_8bit(image, a, b))
    return mutual_information(ref_vol, candidate, n_bins)


def _sweep(
    bank: GaborBank,
    ref_vol: np.ndarray,
    image: np.ndarray,
    candidates: np.ndarray,
    *,
    fixed: float,
    edge: str,
    n_bins: int,
    n_jobs: int,
) -> np.ndarray:
    """Evaluate MI for every candidate edge value.

    Parameters
    ----------
    edge:
        ``"right"`` -> candidates are ``b`` values with lower edge fixed at
        ``fixed``; ``"left"`` -> candidates are ``a`` values with upper edge
        fixed at ``fixed``.
    n_jobs:
        ``1`` -> serial; otherwise a thread pool of this size (shared-memory, no
        pickling of the bank/reference).

    Returns
    -------
    np.ndarray
        MI value per candidate, aligned with ``candidates``.
    """
    if edge == "right":
        def one(val: float) -> float:
            return _mi_for_window(bank, ref_vol, image, fixed, val, n_bins)
    elif edge == "left":
        def one(val: float) -> float:
            return _mi_for_window(bank, ref_vol, image, val, fixed, n_bins)
    else:  # pragma: no cover - guarded by callers
        raise ValueError("edge must be 'right' or 'left'")

    if n_jobs == 1:
        return np.array([one(v) for v in candidates], dtype=float)

    try:
        from joblib import Parallel, delayed
    except ImportError:  # pragma: no cover - optional dependency
        return np.array([one(v) for v in candidates], dtype=float)

    # Threads share the cached kernel spectra and reference volume; the heavy
    # numerical work (FFTs, histograms) drops the GIL enough to scale.
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(one)(v) for v in candidates
    )
    return np.array(results, dtype=float)


def sweep_right_edge(
    bank: GaborBank,
    ref_vol: np.ndarray,
    image: np.ndarray,
    st: float,
    bmax: float,
    bmin: float,
    amin: float,
    n_bins: int = 257,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep the upper edge ``b`` downward (``mutual_information_gabor_right_edge.m``).

    With the lower edge fixed at ``amin``, evaluate every ``b`` in
    ``bmax : -st : bmin``.

    Returns
    -------
    (mis, B):
        MI per candidate and the candidate ``b`` grid.
    """
    grid = _colon(bmax, -st, bmin)
    mis = _sweep(bank, ref_vol, image, grid, fixed=amin, edge="right",
                 n_bins=n_bins, n_jobs=n_jobs)
    return mis, grid


def sweep_left_edge(
    bank: GaborBank,
    ref_vol: np.ndarray,
    image: np.ndarray,
    st: float,
    amax: float,
    amin: float,
    bmax: float,
    n_bins: int = 257,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep the lower edge ``a`` upward (``mutual_information_gabor_left_edge.m``).

    With the upper edge fixed at ``bmax`` (the current ``best_b``), evaluate
    every ``a`` in ``amin : st : amax``.

    Returns
    -------
    (mis, A):
        MI per candidate and the candidate ``a`` grid.
    """
    grid = _colon(amin, st, amax)
    mis = _sweep(bank, ref_vol, image, grid, fixed=bmax, edge="left",
                 n_bins=n_bins, n_jobs=n_jobs)
    return mis, grid


def grail(image: np.ndarray, config: GrailConfig | None = None) -> tuple[float, float]:
    """Find the optimal intensity window ``(a, b)`` for ``image`` (``grail.m``).

    Parameters
    ----------
    image:
        2-D high-dynamic-range intensity image (e.g. a 12-bit mammogram).
    config:
        :class:`grail.config.GrailConfig`; defaults reproduce the legacy
        ``grail(image)`` call (``u=3, v=6, delta0=300, kmax=3, scale=1``).

    Returns
    -------
    (a, b):
        Optimal lower and upper window limits. Derive ``WL = (b - a) / 2`` and
        ``WW = b - a`` via :func:`grail.config.window_level` /
        :func:`grail.config.window_width`.
    """
    cfg = config or GrailConfig()
    image = np.asarray(image, dtype=float)

    if cfg.scale != 1.0:
        from skimage.transform import rescale
        image = rescale(image, cfg.scale, anti_aliasing=True, preserve_range=True)

    bank = GaborBank(cfg)
    bank.prepare(image.shape)

    # Reference decomposition of the ORIGINAL image -- computed exactly once.
    ref_vol = bank.decompose(image)

    img_max = float(image.max())
    img_min = float(image.min())
    img_mean = float(round_half_up(image.mean()))

    bmax, bmin = img_max, img_mean
    amin, amax = img_min, img_mean
    best_a, best_b = amin, bmax

    for st in make_steps(cfg.delta0, cfg.kmax):
        mis_b, grid_b = sweep_right_edge(
            bank, ref_vol, image, st, bmax, bmin, amin,
            n_bins=cfg.n_bins, n_jobs=cfg.n_jobs,
        )
        best_b = float(grid_b[int(np.argmax(mis_b))])

        mis_a, grid_a = sweep_left_edge(
            bank, ref_vol, image, st, amax, amin, best_b,
            n_bins=cfg.n_bins, n_jobs=cfg.n_jobs,
        )
        best_a = float(grid_a[int(np.argmax(mis_a))])

        amin = max(best_a - st, 0.0)
        amax = best_a + st
        bmin = best_b - st
        bmax = min(best_b + st, img_max)

    return best_a, best_b
