"""pythonic_grail -- a modernized Python port of the GRAIL intensity-windowing
algorithm (Albiol, Corbi & Albiol, *Medical Physics*, 2017).

GRAIL finds the intensity window ``[a, b]`` that maximizes the mutual
information between the Gabor decomposition of a high-dynamic-range image and the
Gabor decomposition of its 8-bit-windowed rendering.

Phases 1 & 2 (the numerical engine and FFT-accelerated signal processing) are
implemented. The coordinate-descent search and CLI arrive in Phase 3, after
which :func:`grail` becomes available from this namespace.
"""

from __future__ import annotations

from .config import GrailConfig, window_level, window_width
from .fast import rate_distortion_window
from .gabor import GaborBank, gabor_decomposition, gabor_filter_bank
from .io import load_image
from .metrics import entropy, joint_entropy, mutual_information
from .quantize import quantize_8bit, round_half_up

__all__ = [
    "GrailConfig",
    "window_level",
    "window_width",
    "rate_distortion_window",
    "GaborBank",
    "gabor_decomposition",
    "gabor_filter_bank",
    "load_image",
    "entropy",
    "joint_entropy",
    "mutual_information",
    "quantize_8bit",
    "round_half_up",
]

__version__ = "0.2.0.dev0"  # 0.x: phases 1-2 (numerical core + signal processing)

try:  # search.grail lands in Phase 3; expose it once present.
    from .search import grail  # noqa: F401

    __all__.append("grail")
except ImportError:  # pragma: no cover
    pass
