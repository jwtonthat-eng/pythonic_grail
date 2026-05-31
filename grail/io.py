"""Image loading for GRAIL.

The legacy ``grail.m`` tried ``imread`` first and fell back to ``dicomread``.
Here the primary target is DICOM (``.dcm``) via :mod:`pydicom`, with the loader
hidden behind a single :func:`load_image` entry point so that adding TIFF / PNG
support later is a localised change.

By default the *raw stored pixel values* are returned (no rescale slope /
intercept applied), matching the legacy behaviour. Pass ``apply_rescale=True``
(or set it on :class:`grail.config.GrailConfig`) to obtain rescaled values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _load_dicom(path: Path, apply_rescale: bool) -> np.ndarray:
    """Load a DICOM file's pixel data as a 2-D float array."""
    import pydicom  # imported lazily so non-DICOM workflows need not install it

    ds = pydicom.dcmread(str(path))
    pixels = ds.pixel_array

    if apply_rescale:
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        pixels = pixels.astype(float) * slope + intercept

    return _to_2d_float(pixels)


def _load_with_imageio(path: Path) -> np.ndarray:
    """Load a non-DICOM raster (TIFF / PNG / ...) via imageio, if available.

    This is the documented extension point. It is intentionally light: GRAIL
    only ever consumes a single-channel intensity image, so multi-channel inputs
    are reduced to luminance.
    """
    try:
        import imageio.v3 as iio
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            f"Reading {path.suffix} files requires the optional 'imageio' "
            "dependency (pip install imageio)."
        ) from exc

    return _to_2d_float(np.asarray(iio.imread(str(path))))


def _to_2d_float(pixels: np.ndarray) -> np.ndarray:
    """Collapse to a single channel and return a float64 2-D array."""
    pixels = np.asarray(pixels)
    if pixels.ndim == 3:
        # Reduce RGB(A) to luminance, matching MATLAB's implicit rgb2gray path.
        rgb = pixels[..., :3].astype(float)
        pixels = rgb @ np.array([0.2989, 0.5870, 0.1140])
    elif pixels.ndim != 2:
        raise ValueError(f"unsupported image dimensionality: {pixels.shape}")
    return pixels.astype(float)


def load_image(path: str | Path, apply_rescale: bool = False) -> np.ndarray:
    """Load an image as a 2-D float64 array.

    Parameters
    ----------
    path:
        Path to the image. ``.dcm`` (and extension-less files) are read as
        DICOM; ``.tif``/``.tiff``/``.png``/``.jpg``/``.jpeg`` are read via
        imageio if it is installed.
    apply_rescale:
        DICOM only -- apply ``RescaleSlope``/``RescaleIntercept``. Defaults to
        ``False`` to match the legacy code (raw stored pixels).

    Returns
    -------
    np.ndarray
        2-D float64 intensity image.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    dicom_like = suffix in {".dcm", ".dicom", ""}
    raster = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

    if dicom_like:
        return _load_dicom(path, apply_rescale)
    if suffix in raster:
        return _load_with_imageio(path)

    # Unknown extension: try DICOM first (mirrors the legacy try/except), then
    # fall back to a generic raster reader.
    try:
        return _load_dicom(path, apply_rescale)
    except Exception:
        return _load_with_imageio(path)
