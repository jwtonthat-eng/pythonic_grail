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
└── search.py     (Phase 3) make_steps, sweeps, grail()
tests/            pytest suite (metrics, gabor, regression)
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

## Develop

```bash
pip install -e .[dev,raster,parallel]
pytest -q
```
