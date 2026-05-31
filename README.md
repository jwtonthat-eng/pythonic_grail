# pythonic_grail

A modernized Python 3.10+ port of **GRAIL** (*Gabor-relying adjustment of image
levels*), the perceptual intensity-windowing algorithm of Albiol, Corbi &
Albiol, *Medical Physics*, 2017 (DOI: 10.1002/mp.12144).

GRAIL finds the intensity window `[a, b]` that maximizes the **mutual
information** between the Gabor decomposition of a high-dynamic-range image
(e.g. a 12-bit mammogram) and the Gabor decomposition of its 8-bit-windowed
rendering. From the result, `WL = (b - a) / 2` and `WW = b - a`.

## Status

| Phase | Scope | State |
|-------|-------|-------|
| 1 | Config + numerical engine (`config`, `quantize`, `metrics`) | ✅ done |
| 2 | Signal processing (`io`, `gabor`, FFT-accelerated) | ✅ done |
| 3 | Coordinate-descent search + caching (`search`) | ✅ done |
| 4 | CLI (`run_grail.py`) + regression tests | ✅ done |

## Usage

```bash
# Default parameters (matches legacy grail('img.dcm'))
python run_grail.py mammogram.dcm

# Custom Gabor sizing, parallel sweep, JSON output
python run_grail.py mammogram.dcm --u 3 --v 6 --kmax 3 --n-jobs 4 --json
```

```python
from grail import grail, GrailConfig, load_image, window_level, window_width

image = load_image("mammogram.dcm")
a, b = grail(image, GrailConfig(u=3, v=6, delta0=300, kmax=3))
print(a, b, window_level(a, b), window_width(a, b))
```

## Layout

```
grail/
├── config.py     GrailConfig dataclass + WL/WW helpers
├── io.py         load_image() — DICOM (extensible to TIFF/PNG)
├── quantize.py   quantize_8bit() + MATLAB-faithful round_half_up()
├── metrics.py    entropy / joint_entropy / mutual_information
├── gabor.py      gabor_filter_bank + GaborBank (spatial & FFT paths)
└── search.py     make_steps, sweeps, grail()
tests/            pytest suite (metrics, gabor, regression)
tests/data/       sample_mammogram_small.dcm — tiny de-identified DICOM fixture
scripts/          make_demo.py — renders the iterative-search animation
docs/             grail_demo.gif (animation of the search)
```

## Demo

The iterative coordinate-descent search, visualised on a real **de-identified**
mammogram (left: the 8-bit-windowed image for each candidate; right: the mutual
information traced across the sweep, with the running best marked). The lower
edge `a` converges to the dark background while the upper edge `b` settles where
perceptual information peaks:

![GRAIL iterative search](docs/grail_demo.gif)

Regenerate it from any image, or use the PHI-free synthetic phantom:

```bash
python scripts/make_demo.py your_image.dcm --scale 0.3 --out docs/grail_demo.gif
python scripts/make_demo.py --synthetic --out docs/grail_demo.gif
```

## Results on real mammograms (half vs quarter resolution)

GRAIL was run end-to-end on four real **de-identified** screening mammograms
(native 4084×3328, 12-bit) at half (0.5) and quarter (0.25) scale. Runs used the
default bank (`u=3, v=6`, `Δ=300`, `kmax=3`) in single precision (`use_float32`),
**single-threaded**, on the project's reference sandbox (4 vCPU, 3.8 GB RAM).

| View  | Scale | Resolution | a | b | WL | WW | Time (s) |
|-------|-------|------------|---|---|----|----|----------|
| R_CC  | 0.50  | 1664×2042  | 0   | 2035 | 1018 | 2035 | 185.9 |
| R_CC  | 0.25  | 832×1021   | 0   | 2032 | 1016 | 2032 | 44.9  |
| L_CC  | 0.50  | 1664×2042  | 3   | 1893 | 945  | 1890 | 184.9 |
| L_CC  | 0.25  | 832×1021   | 0   | 2048 | 1024 | 2048 | 44.9  |
| R_ML  | 0.50  | 1664×2042  | 0   | 2060 | 1030 | 2060 | 186.4 |
| R_ML  | 0.25  | 832×1021   | 0   | 2070 | 1035 | 2070 | 45.4  |
| L_ML  | 0.50  | 1664×2042  | 0   | 2018 | 1009 | 2018 | 187.6 |
| L_ML  | 0.25  | 832×1021   | 0   | 2031 | 1015 | 2031 | 47.0  |

Observations: the lower limit `a` pins to the dark background (0–3) in every
case; quartering the scale (¼ the pixels) cuts runtime ~4× (avg **186 s → 46 s**)
while the recovered upper limit `b` stays within ~1–2% across scales for three of
the four views. L_CC is the outlier (1893 vs 2048, ~8%), a reminder that
aggressive downscaling can shift the optimum — full-resolution runs are
recommended when fidelity matters.

Before/after panels (left: naive full-range map; right: GRAIL window), top row
half scale, bottom row quarter scale:

| | |
|---|---|
| ![R_CC](docs/results/grail_R_CC.png) | ![L_CC](docs/results/grail_L_CC.png) |
| ![R_ML](docs/results/grail_R_ML.png) | ![L_ML](docs/results/grail_L_ML.png) |

Reproduce with:

```bash
python scripts/benchmark_scales.py image.dcm --label R_CC --scales 0.5 0.25 --out-dir docs/results
```

## Design notes

- **Algorithm fidelity over bit-pattern matching.** The math (Gabor bank, MI
  metric, coordinate descent) matches the legacy MATLAB; minor numeric drift
  from resize/interpolation/rounding is accepted.
- **FFT-accelerated filtering with a cached kernel spectrum** replaces the
  legacy per-candidate spatial re-filtering (~38× faster per decomposition in a
  512×512 / 18-kernel benchmark).
- **Faithful numeric traps handled:** `imfilter` = correlation + zero-pad (not
  convolution); MATLAB 1-based `accumarray` `+1` dropped; half-away-from-zero
  rounding; active-range histogram bins.
- The legacy non-square `reshape` scramble is intentionally skipped: it applies
  the same permutation to both volumes and MI is permutation-invariant, so the
  metric is unchanged.

## Performance & memory

- **FFT path with a cached kernel spectrum:** ~38× faster per decomposition than
  spatial correlation (512×512, 18 kernels). The reference decomposition is
  computed once per `grail()` call; candidate sweeps can run on a thread pool
  (`n_jobs > 1`) that shares the cached bank without pickling.
- **`use_float32=True`** stores the kernel spectra (`complex64`) and feature
  volumes (`float32`) in single precision, roughly halving peak RAM, and the FFT
  path preallocates its output and frees per-kernel temporaries. Accuracy drift
  vs `float64` is < 0.5 on the 0..256 feature scale — far below the search step.
- **Rule of thumb:** peak RAM ≈ kernel-spectrum cache + two live feature volumes.
  A full-resolution 3328×2560 mammogram with the default 18-kernel bank needs
  ~5 GB at `float32`; downscale via `scale` (e.g. `0.5`) on memory-constrained
  machines.

## Testing & validation

```bash
pip install -e .[dev,raster,parallel]
pytest -q          # 32 passing, 1 skipped
```

Coverage includes: analytic entropy/MI checks, MI permutation-invariance (the
property that justifies dropping the legacy reshape), `imfilter`
correlation-vs-convolution, FFT-vs-spatial agreement to 1e-6 on square and
non-square images, float32-vs-float64 closeness, exact `make_steps`/range
construction, end-to-end `grail()` invariants and determinism, and
serial-vs-parallel equivalence.

A real-data regression harness compares `grail()` against the published
`GRAIL min`/`GRAIL max` columns of `observers.tsv`; it is **skipped** unless the
mammograms are supplied:

```bash
GRAIL_TEST_DATA=/path/to/images_plus_observers_tsv pytest -q tests/test_regression.py
```

GRAIL has been run end-to-end on a real 3328×2560 12-bit mammogram, producing a
clean, converged window (e.g. `[a≈0, b≈1950]`, lower edge pinned to the black
background — as expected for a mammogram) with results consistent across
downscale factors.
