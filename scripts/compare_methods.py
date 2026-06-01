#!/usr/bin/env python3
"""Compare GRAIL vs the rate-distortion (Tier 4) windowing, with timing + panels.

For an image and a set of scales, runs three windowing methods -- GRAIL
(Gabor-MI coordinate descent), rate-distortion (pure), and rate-distortion
(gradient-weighted) -- times each, and renders a before/after grid: one row per
scale, columns = [before (full-range), GRAIL, RD, RD-grad].

Usage
-----
    python scripts/compare_methods.py image.dcm --label R_CC \\
        --scales 0.5 0.25 --out-dir docs/results

Prints one JSON summary line per scale (consumed when assembling the README).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from grail.config import GrailConfig, window_level, window_width
from grail.fast import rate_distortion_window
from grail.io import load_image
from grail.quantize import round_half_up
from grail.search import grail


def _before(image: np.ndarray) -> np.ndarray:
    mn, mx = float(image.min()), float(image.max())
    return np.clip((image - mn) / (mx - mn) * 255.0, 0, 255)


def _after(image: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip(round_half_up((image - a) / (b - a) * 255.0), 0, 255)


def _time(fn) -> tuple[tuple[float, float], float]:
    t0 = time.perf_counter()
    a, b = fn()
    return (a, b), time.perf_counter() - t0


def compare(image_path: str, label: str, scales: list[float], out_dir: str) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.transform import rescale

    raw = load_image(image_path)
    results = []
    rows = []  # per scale: (scale, before, [(name, a, b, secs, after), ...])

    for scale in scales:
        img = rescale(raw, scale, anti_aliasing=True, preserve_range=True) if scale != 1.0 else raw
        cfg = GrailConfig(u=3, v=6, delta0=300, kmax=3, use_float32=True)

        methods = []
        (a, b), t = _time(lambda: grail(img, cfg));                       methods.append(("GRAIL", a, b, t))
        (a, b), t = _time(lambda: rate_distortion_window(img, False));    methods.append(("RD", a, b, t))
        (a, b), t = _time(lambda: rate_distortion_window(img, True));     methods.append(("RD-grad", a, b, t))

        rec = {"label": label, "scale": scale, "shape": list(img.shape)}
        for name, a, b, t in methods:
            rec[name] = {"a": round(a, 1), "b": round(b, 1),
                         "wl": round(window_level(a, b), 1),
                         "ww": round(window_width(a, b), 1),
                         "seconds": round(t, 3)}
        results.append(rec)
        print(json.dumps(rec), flush=True)
        rows.append((scale, _before(img),
                     [(n, a, b, t, _after(img, a, b)) for (n, a, b, t) in methods]))

    # Render: one row per scale; columns = before, GRAIL, RD, RD-grad.
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ncols = 4
    fig, axes = plt.subplots(len(rows), ncols, figsize=(3.0 * ncols, 3.4 * len(rows)))
    if len(rows) == 1:
        axes = axes[np.newaxis, :]
    for r, (scale, before, afters) in enumerate(rows):
        step = max(1, before.shape[1] // 360)
        sl = (slice(None, None, step), slice(None, None, step))
        axes[r, 0].imshow(before[sl], cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_title(f"{label} x{scale:g}\nbefore (full-range)", fontsize=8)
        for c, (name, a, b, t, after) in enumerate(afters, start=1):
            axes[r, c].imshow(after[sl], cmap="gray", vmin=0, vmax=255)
            tlabel = f"{t*1000:.0f} ms" if t < 1 else f"{t:.1f} s"
            axes[r, c].set_title(f"{name}: [{a:.0f}, {b:.0f}]\n"
                                 f"WW={window_width(a,b):.0f} | {tlabel}", fontsize=8)
        for c in range(ncols):
            axes[r, c].axis("off")
    fig.suptitle(f"GRAIL vs rate-distortion windowing — {label}", fontsize=12)
    fig.tight_layout()
    png = out / f"compare_{label}.png"
    fig.savefig(png, dpi=105, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--label", required=True)
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.25])
    p.add_argument("--out-dir", default="docs/results")
    args = p.parse_args(argv)
    compare(args.image, args.label, args.scales, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
