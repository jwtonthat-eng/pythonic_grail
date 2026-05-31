#!/usr/bin/env python3
"""Render an animated GIF of GRAIL's iterative intensity search.

For every candidate window the coordinate descent evaluates, a frame is drawn
showing (left) the 8-bit-windowed image for that candidate and (right) the
mutual-information curve being traced for the current sweep, with the running
best highlighted. This reproduces, in spirit, the original ``gabordemo.gif``.

Usage
-----
Synthetic phantom (no external data, PHI-safe -- this is what ships in the repo)::

    python scripts/make_demo.py --synthetic --out docs/grail_demo.gif

A real image (e.g. a DICOM); downscale for a manageable GIF::

    python scripts/make_demo.py path/to/image.dcm --scale 0.3 --out demo.gif
"""

from __future__ import annotations

import argparse

import numpy as np

from grail.config import GrailConfig
from grail.gabor import GaborBank
from grail.quantize import round_half_up
from grail.search import make_steps, sweep_left_edge, sweep_right_edge


def synthetic_phantom(size: int = 256, seed: int = 0) -> np.ndarray:
    """A PHI-free '12-bit' phantom: smooth tissue + bright specks + soft edge."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = size / 2.0
    r = np.hypot(xx - cx, yy - cy)
    tissue = 1400 + 700 * np.exp(-(r ** 2) / (2 * (size / 3) ** 2))
    tissue += 350 * np.sin(xx / 11.0) * np.cos(yy / 13.0)
    img = tissue + rng.normal(0, 90, size=(size, size))
    # A handful of bright "microcalcification" specks.
    for _ in range(40):
        y, x = rng.integers(size // 4, 3 * size // 4, size=2)
        img[y:y + 2, x:x + 2] += rng.uniform(900, 1500)
    return img.clip(0, 4095).astype(float)


def _display8(image: np.ndarray, a: float, b: float) -> np.ndarray:
    """The literal 8-bit display ramp for window [a, b]."""
    return np.clip(round_half_up((image - a) / (b - a) * 255.0), 0, 255)


def _capture(image: np.ndarray, cfg: GrailConfig):
    """Run the search, yielding a frame descriptor per candidate evaluated."""
    bank = GaborBank(cfg)
    bank.prepare(image.shape)
    ref = bank.decompose(image)

    img_max = float(image.max())
    img_min = float(image.min())
    img_mean = float(round_half_up(image.mean()))
    bmax, bmin = img_max, img_mean
    amin, amax = img_min, img_mean
    best_a, best_b = amin, bmax

    frames = []
    for st in make_steps(cfg.delta0, cfg.kmax):
        mis_b, grid_b = sweep_right_edge(bank, ref, image, st, bmax, bmin, amin,
                                         n_bins=cfg.n_bins, n_jobs=cfg.n_jobs)
        best_idx = int(np.argmax(mis_b))
        for k in range(len(grid_b)):
            frames.append(dict(step=st, edge="upper b", a=amin, b=float(grid_b[k]),
                               grid=grid_b, mis=mis_b, upto=k,
                               best_val=float(grid_b[best_idx]), xlabel="b (upper limit)"))
        best_b = float(grid_b[best_idx])

        mis_a, grid_a = sweep_left_edge(bank, ref, image, st, amax, amin, best_b,
                                        n_bins=cfg.n_bins, n_jobs=cfg.n_jobs)
        best_idx = int(np.argmax(mis_a))
        for k in range(len(grid_a)):
            frames.append(dict(step=st, edge="lower a", a=float(grid_a[k]), b=best_b,
                               grid=grid_a, mis=mis_a, upto=k,
                               best_val=float(grid_a[best_idx]), xlabel="a (lower limit)"))
        best_a = float(grid_a[best_idx])

        amin = max(best_a - st, 0.0)
        amax = best_a + st
        bmin = best_b - st
        bmax = min(best_b + st, img_max)

    return frames, (best_a, best_b)


def make_demo(image: np.ndarray, cfg: GrailConfig, out_path: str,
              fps: float = 6.0, disp_width: int = 300) -> tuple[float, float]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import imageio.v2 as imageio

    frames, (best_a, best_b) = _capture(image, cfg)

    # Downsample the displayed image for a compact GIF.
    step = max(1, image.shape[1] // disp_width)
    sl = (slice(None, None, step), slice(None, None, step))

    rendered = []
    for i, fr in enumerate(frames):
        fig, (axim, axmi) = plt.subplots(1, 2, figsize=(6.4, 3.2), dpi=100)
        disp = _display8(image, fr["a"], fr["b"])[sl]
        axim.imshow(disp, cmap="gray", vmin=0, vmax=255)
        axim.axis("off")
        axim.set_title(f"window [a={fr['a']:.0f}, b={fr['b']:.0f}]", fontsize=10)

        g, m, k = fr["grid"], fr["mis"], fr["upto"]
        axmi.plot(g[:k + 1], m[:k + 1], "-o", ms=3, color="#1f77b4")
        axmi.plot([fr["b"] if fr["edge"].endswith("b") else fr["a"]], [m[k]],
                  "o", ms=8, color="#d62728")
        axmi.axvline(fr["best_val"], color="#2ca02c", ls="--", lw=1, label="best so far")
        finite = m[np.isfinite(m)]
        if finite.size:
            pad = 0.05 * (finite.max() - finite.min() + 1e-9)
            axmi.set_ylim(finite.min() - pad, finite.max() + pad)
        axmi.set_xlabel(fr["xlabel"]); axmi.set_ylabel("mutual information (bits)")
        axmi.set_title(f"step Δ={fr['step']:.0f}  |  sweeping {fr['edge']}", fontsize=10)
        axmi.legend(loc="lower center", fontsize=8)
        fig.suptitle("GRAIL iterative intensity search", fontsize=12)
        fig.tight_layout()

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        rendered.append(buf)
        plt.close(fig)

    # Hold the final frame a little longer.
    rendered.extend([rendered[-1]] * int(fps))
    imageio.mimsave(out_path, rendered, fps=fps, loop=0)
    return best_a, best_b


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("image", nargs="?", help="Path to an input image (DICOM/raster).")
    src.add_argument("--synthetic", action="store_true", help="Use a PHI-free phantom.")
    p.add_argument("--out", default="grail_demo.gif", help="Output GIF path.")
    p.add_argument("--scale", type=float, default=1.0, help="Pre-resize factor.")
    p.add_argument("--u", type=int, default=3)
    p.add_argument("--v", type=int, default=6)
    p.add_argument("--delta0", type=int, default=300)
    p.add_argument("--kmax", type=int, default=3)
    p.add_argument("--fps", type=float, default=6.0)
    args = p.parse_args(argv)

    if args.synthetic:
        image = synthetic_phantom()
    else:
        from grail.io import load_image
        image = load_image(args.image)
        if args.scale != 1.0:
            from skimage.transform import rescale
            image = rescale(image, args.scale, anti_aliasing=True, preserve_range=True)

    cfg = GrailConfig(u=args.u, v=args.v, delta0=args.delta0, kmax=args.kmax,
                      use_float32=True)
    a, b = make_demo(image, cfg, args.out, fps=args.fps)
    print(f"wrote {args.out}  (GRAIL window a={a:.0f}, b={b:.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
