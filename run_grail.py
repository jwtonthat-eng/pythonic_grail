#!/usr/bin/env python3
"""Command-line interface for GRAIL intensity windowing.

Examples
--------
Default parameters (matches the legacy ``grail('img.dcm')``)::

    python run_grail.py mammogram.dcm

Custom Gabor sizing, parallel sweep, JSON output::

    python run_grail.py mammogram.dcm --u 3 --v 6 --delta0 300 --kmax 3 \\
        --n-jobs 4 --json
"""

from __future__ import annotations

import argparse
import json
import sys

from grail.config import GrailConfig, window_level, window_width
from grail.io import load_image
from grail.search import grail


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="grail",
        description="Find the optimal 8-bit display window [a, b] for a "
                    "high-dynamic-range (e.g. 12-bit mammographic) image.",
    )
    p.add_argument("image", help="Path to the input image (DICOM by default).")
    p.add_argument("--u", type=int, default=3, help="Gabor scales/frequencies (default 3).")
    p.add_argument("--v", type=int, default=6, help="Gabor orientations (default 6).")
    p.add_argument("--delta0", type=int, default=300, help="Initial search span (default 300).")
    p.add_argument("--kmax", type=int, default=3, help="Max refinement iterations (default 3).")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Pre-resize factor; 1.0 = no resize (default 1.0).")
    p.add_argument("--filter-size", type=int, default=39,
                   help="Odd Gabor kernel side length (default 39).")
    p.add_argument("--n-bins", type=int, default=257,
                   help="Histogram bins for the MI estimator (default 257).")
    p.add_argument("--no-fft", action="store_true",
                   help="Use direct spatial correlation instead of the FFT path.")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Worker threads for the candidate sweep (default 1).")
    p.add_argument("--apply-rescale", action="store_true",
                   help="Apply DICOM RescaleSlope/Intercept (default: raw pixels).")
    p.add_argument("--json", action="store_true",
                   help="Emit results as JSON instead of human-readable text.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config = GrailConfig(
        u=args.u,
        v=args.v,
        delta0=args.delta0,
        kmax=args.kmax,
        scale=args.scale,
        filter_size=args.filter_size,
        n_bins=args.n_bins,
        use_fft=not args.no_fft,
        n_jobs=args.n_jobs,
        apply_rescale=args.apply_rescale,
    )

    try:
        image = load_image(args.image, apply_rescale=config.apply_rescale)
    except Exception as exc:  # pragma: no cover - user-facing error path
        print(f"error: could not load '{args.image}': {exc}", file=sys.stderr)
        return 2

    a, b = grail(image, config)
    wl, ww = window_level(a, b), window_width(a, b)

    if args.json:
        print(json.dumps({"a": a, "b": b, "window_level": wl, "window_width": ww}))
    else:
        print(f"image      : {args.image}  ({image.shape[1]}x{image.shape[0]})")
        print(f"window [a,b]: [{a:.0f}, {b:.0f}]")
        print(f"WL / WW     : {wl:.1f} / {ww:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
