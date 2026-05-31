#!/usr/bin/env python3
"""Benchmark GRAIL across downscale factors and render before/after panels.

For each scale, the script downsamples the image, times a full ``grail()`` run,
records the resulting window, and renders a before/after comparison (naive
full-range map vs the GRAIL 8-bit window). One figure per image is written with
one row per scale.

Usage
-----
    python scripts/benchmark_scales.py image.dcm --label R_CC \\
        --scales 0.5 0.25 --out-dir docs/results

Prints a JSON summary line per scale (consumed when assembling the README
table).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from grail.config import GrailConfig, window_level, window_width
from grail.io import load_image
from grail.quantize import round_half_up
from grail.search import grail


def _display_before(image: np.ndarray) -> np.ndarray:
    mn, mx = float(image.min()), float(image.max())
    return np.clip((image - mn) / (mx - mn) * 255.0, 0, 255)


def _display_after(image: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip(round_half_up((image - a) / (b - a) * 255.0), 0, 255)


def benchmark(image_path: str, label: str, scales: list[float],
              out_dir: str, n_jobs: int = 1) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.transform import rescale

    raw = load_image(image_path)
    results = []
    panels = []  # (scale, before, after, a, b)

    for scale in scales:
        img = rescale(raw, scale, anti_aliasing=True, preserve_range=True) if scale != 1.0 else raw
        cfg = GrailConfig(u=3, v=6, delta0=300, kmax=3, use_float32=True, n_jobs=n_jobs)

        t0 = time.perf_counter()
        a, b = grail(img, cfg)
        elapsed = time.perf_counter() - t0

        rec = dict(label=label, scale=scale, shape=list(img.shape),
                   a=round(a, 1), b=round(b, 1),
                   wl=round(window_level(a, b), 1), ww=round(window_width(a, b), 1),
                   seconds=round(elapsed, 1))
        results.append(rec)
        print(json.dumps(rec), flush=True)
        panels.append((scale, _display_before(img), _display_after(img, a, b), a, b, elapsed))

    # Render a grid: one row per scale, columns = before / after.
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(panels)
    fig, axes = plt.subplots(n, 2, figsize=(7, 4.2 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    for r, (scale, before, after, a, b, elapsed) in enumerate(panels):
        # Downsample display for a compact PNG.
        step = max(1, before.shape[1] // 460)
        sl = (slice(None, None, step), slice(None, None, step))
        axes[r, 0].imshow(before[sl], cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_title(f"{label}  scale {scale:g}  ({before.shape[1]}x{before.shape[0]})\n"
                             f"before: full-range map", fontsize=9)
        axes[r, 1].imshow(after[sl], cmap="gray", vmin=0, vmax=255)
        axes[r, 1].set_title(f"after: GRAIL [a={a:.0f}, b={b:.0f}]\n"
                             f"WL={window_level(a,b):.0f} WW={window_width(a,b):.0f}  |  {elapsed:.1f}s",
                             fontsize=9)
        for c in (0, 1):
            axes[r, c].axis("off")
    fig.suptitle(f"GRAIL before/after — {label}", fontsize=12)
    fig.tight_layout()
    png_path = out / f"grail_{label}.png"
    fig.savefig(png_path, dpi=105, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png_path}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--label", required=True)
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.25])
    p.add_argument("--out-dir", default="docs/results")
    p.add_argument("--n-jobs", type=int, default=1)
    args = p.parse_args(argv)
    benchmark(args.image, args.label, args.scales, args.out_dir, args.n_jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
