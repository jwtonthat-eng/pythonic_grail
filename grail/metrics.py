"""Information-theoretic metrics: entropy, joint entropy, mutual information.

Ports of ``entropy.m``, ``joint_entropy.m`` and ``mutual_information.m``.

All three operate on a *feature volume* of shape ``(R, C, K)`` -- the stack of
``K = u * v`` Gabor magnitude planes produced by :mod:`grail.gabor`. Each plane
is treated independently; the per-plane Shannon quantities are averaged over the
``K`` planes (this averaging-over-planes behaviour is exactly what the MATLAB
code does via its ``ent / ndim`` final line, and it is the operational
definition of the paper's perceptual metric Q).

Numerical-fidelity notes
-------------------------
* **0-based indexing.** ``joint_entropy.m`` builds its 2-D histogram with
  ``accumarray(round([x y] + 1), ...)``; the ``+ 1`` is purely MATLAB's 1-based
  indexing and is dropped here.
* **Bin range.** Gabor planes are normalised to ``[0, 256]``, so we bin over the
  257 integer values ``0..256`` rather than the legacy ``0:2^16``. The discarded
  high bins only ever held an ``eps`` baseline (~1e-9 total), negligible against
  the search step size.
* **eps protection.** ``eps`` is added to every probability before ``log2`` to
  avoid ``log2(0)``, matching the MATLAB ``p = H/sum(H) + eps`` line. We add it
  to *all* bins (occupied and empty) exactly as the original did, so the small
  constant baseline largely cancels in ``MI = H(X) + H(Y) - H(X, Y)``.
* **Rounding.** Values are rounded half-up before binning (see
  :func:`grail.quantize.round_half_up`).
"""

from __future__ import annotations

import numpy as np

from .quantize import round_half_up

EPS: float = float(np.finfo(float).eps)


def _as_volume(arr: np.ndarray) -> np.ndarray:
    """Coerce a 2-D plane to a single-plane ``(R, C, 1)`` volume."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"expected a 2-D or 3-D array, got shape {arr.shape}")


def _bin_indices(plane: np.ndarray, n_bins: int) -> np.ndarray:
    """Round half-up, clip to ``[0, n_bins - 1]`` and flatten to int indices."""
    idx = round_half_up(plane).astype(np.int64)
    np.clip(idx, 0, n_bins - 1, out=idx)
    return idx.ravel()


def entropy(volume: np.ndarray, n_bins: int = 257) -> float:
    """Mean per-plane Shannon entropy of a Gabor feature volume (Eq. 3).

    Port of ``entropy.m``. For each of the ``K`` planes a 1-D intensity histogram
    is formed, converted to a probability mass function (``+ eps``), and its
    Shannon entropy ``-sum p log2 p`` accumulated; the total is divided by ``K``.

    Parameters
    ----------
    volume:
        ``(R, C, K)`` feature volume, or a bare ``(R, C)`` plane.
    n_bins:
        Number of integer intensity bins (default 257 -> values 0..256).

    Returns
    -------
    float
        Mean entropy in bits.
    """
    vol = _as_volume(volume)
    k_planes = vol.shape[2]
    total = 0.0
    for k in range(k_planes):
        counts = np.bincount(_bin_indices(vol[:, :, k], n_bins), minlength=n_bins)
        p = counts.astype(float) / counts.sum() + EPS
        total += float(np.sum(-p * np.log2(p)))
    return total / k_planes


def joint_entropy(x_vol: np.ndarray, y_vol: np.ndarray, n_bins: int = 257) -> float:
    """Mean per-plane *joint* entropy of two aligned feature volumes (Eq. 5).

    Port of ``joint_entropy.m``. For each plane, a 2-D histogram over the paired
    intensities ``(x, y)`` is built (``n_bins x n_bins``), normalised to a joint
    pmf (``+ eps``), and its entropy accumulated and averaged over planes.

    The two volumes must be the same shape and *aligned* -- plane ``k`` of ``x``
    pairs with plane ``k`` of ``y``, pixel-for-pixel.

    Parameters
    ----------
    x_vol, y_vol:
        Two ``(R, C, K)`` feature volumes (or ``(R, C)`` planes) of equal shape.
    n_bins:
        Side length of the square joint histogram (default 257).

    Returns
    -------
    float
        Mean joint entropy in bits.

    Notes
    -----
    The joint histogram is computed by flattening the 2-D bin index pair into a
    single linear index ``xi * n_bins + yi`` and using :func:`numpy.bincount`,
    which is the fast vectorised equivalent of MATLAB's ``accumarray`` (minus the
    1-based ``+ 1`` shift).
    """
    xv = _as_volume(x_vol)
    yv = _as_volume(y_vol)
    if xv.shape != yv.shape:
        raise ValueError(
            f"x and y volumes must match: {xv.shape} vs {yv.shape}"
        )

    k_planes = xv.shape[2]
    total = 0.0
    cells = n_bins * n_bins
    for k in range(k_planes):
        xi = _bin_indices(xv[:, :, k], n_bins)
        yi = _bin_indices(yv[:, :, k], n_bins)
        linear = xi * n_bins + yi
        counts = np.bincount(linear, minlength=cells)
        p = counts.astype(float) / counts.sum() + EPS
        total += float(np.sum(-p * np.log2(p)))
    return total / k_planes


def mutual_information(
    x_vol: np.ndarray, y_vol: np.ndarray, n_bins: int = 257
) -> float:
    """Mutual information between two aligned feature volumes (Eq. 4).

    Port of ``mutual_information.m``::

        MI = entropy(X) + entropy(Y) - joint_entropy(X, Y)

    This is the perceptual quality score GRAIL maximises: with ``X`` the Gabor
    decomposition of the original image and ``Y`` that of its 8-bit-windowed
    version, a higher value means the 8-bit rendering preserves more of the
    original's perceptually relevant (Gabor) structure.

    Parameters
    ----------
    x_vol, y_vol:
        Two aligned ``(R, C, K)`` feature volumes.
    n_bins:
        Number of intensity bins shared by the marginal and joint estimators.

    Returns
    -------
    float
        Mutual information in bits (>= 0 up to estimator noise).
    """
    return (
        entropy(x_vol, n_bins)
        + entropy(y_vol, n_bins)
        - joint_entropy(x_vol, y_vol, n_bins)
    )
