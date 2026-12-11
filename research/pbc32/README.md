# PBC3.2 experimental research

Base: PBC3.1.2, commit 8245f239f22fa0bcbadb884557ee373b85fdfb78. This is the vectorized bitstream implementation, not the original 3.1. The hosted Space has not been used as the timing baseline. Original learned checkpoint Git blob df8ea77d1c804c8fad35ecb6e3cd0e0267300081 (104903 bytes), all four shipped presets and 20 HPT images.

## Initial sweep

AMD EPYC 9V74, Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1. Four concurrent single-threaded workers, one encode and two decodes per case; independent codec calls, warmed JIT, exclude disk I/O and metric calculation. Full binary stream size and independent decoder verification. Timings are preliminary. Matched-rate values are interpolated on per-image Pareto frontiers over common support; negative rate delta is better.

| Variant | MSE | PSNR dB | bpp | Encode ms | Decode ms | Matched-rate delta | RD wins / 80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 182.05 | 27.670 | .27006 | 471.38 | 85.35 | 0% | 0 |
| A spatial ordering | 182.05 | 27.670 | .27077 | 460.30 | 82.81 | +0.23% | 33 |
| B quantization fitting | 182.37 | 27.682 | .26622 | 478.05 | 81.32 | -2.53% | 21 |
| C error caching | 182.05 | 27.670 | .27006 | 386.96 | 84.33 | 0% | 0 |
| D entropy reranking | 173.56 | 27.939 | .30113 | 508.90 | 84.05 | +0.32% | 5 |
| D-raw raw-bit reranking | 179.90 | 27.747 | .26577 | 538.18 | 84.68 | -3.20% | 10 |
| E predictive grid coding | 182.05 | 27.670 | .28413 | 458.79 | 87.62 | +5.06% | 17 |
| F shared multichannel geometry | 177.36 | 27.897 | .27211 | 609.25 | 83.71 | -7.48% | 24 |
| G adaptive resolution | 166.58 | 28.011 | .3030 | 853.7 | 126.3 | -2.51% | 13 |

C produced byte-identical streams for all 80 image/preset pairs. Serial validation (four images, four presets, three repetitions) reduced mean encoding time from 366.81 to 313.36 ms (14.57% ratio-of-means reduction; mean paired reduction 11.95%). Decode is unchanged algorithmically. Full-sweep ratio-of-means reduction 17.91%; mean paired reduction 16.34%. Additional memory has not been measured. No hosted or user-local timing claim.

## Decisions

- A: reject Morton sorting. No consistent size improvement; changes progressive order.
- B: three projected gradient iterations against separable bicubic interpolation, quantize to existing palette, exact clipped SSE acceptance. Retain. B2 coordinate descent not worthwhile on four-image subset.
- C: maintain exact error arrays and anchor scores incrementally, lazy Numba summed-area table. Prioritize as compatible optimization. C2 hierarchical tree slower.
- D: entropy proxy and distilled entropy action head did not improve RD; raw-bit top-three reranking did. Distill raw-bit policy on an independent larger corpus in future.
- E: median-edge index prediction and bitplane transposition both worsened file size; reject current variants.
- F: geometry reuse across channels is strongest RD candidate; current extra inference/scoring is expensive and requires experimental format v2. Evaluate combined C+B+F and cheaper action selection.
- G: resolution escalation weak RD gain and high cost. Fixed 1MP cap achieved estimated 19.96% matched-rate saving on four-image subset only, at ~158% paired encoding overhead. Sweep fixed caps with C.
- HPT is a development set, not independent holdout; no statistical significance or production concurrency claim.

The original complete research archive is retained in the conversation as PBC32_experiments.zip. The initial benchmark prototypes used scoped module-level overrides and are not suitable for concurrent production encoding. This branch is for experiments, not deployment; preserve main and 3.1.2.


## Follow-up: combined variants and resolution cap sweep

Four HPT images (cat.jpg, googlewiki.png, coast.jpg, monkey.png), all four presets, eight variants, 128 configurations. Single serial encode and decode per case; timing noise is substantial, so treat timings as exploratory. Full independent decoder equality checks passed; C was byte-identical to base on all 16 cases. Reran test32.py (405 predictor/bitplane, 680 cache/rectangle, 26 RGB/RGBA tests).

| Variant | Matched-rate delta | Matched PSNR delta | Mean paired encode delta | RD wins/16 |
|---|---:|---:|---:|---:|
| C | 0% | 0 dB | -16.23% | 0 |
| CB | -3.17% | +0.100 dB | -14.08% | 5 |
| CF | -4.50% | +0.111 dB | +12.39% | 4 |
| CBF | -10.29% | +0.265 dB | +14.48% | 5 |
| C125k | +17.61% | -0.447 dB | -38.21% | 0 |
| C500k | -13.55% | +0.530 dB | +10.98% | 0 |
| C1000k | -19.96% | +1.181 dB | +38.95% | 0 |

Fixed higher caps change the operating points substantially; same-preset files are much larger, and the estimated RD gains only apply to overlapping bitrate/PSNR support. Do not equate these with same-preset savings. C+B and C+500K should be repeated over all 20 images and an independent holdout; CBF is promising but needs search-cost reduction. No release or hosted changes.

## Reproduction on the research branch

From repository root, use the original learned checkpoint and add the root to PYTHONPATH. On Windows PowerShell use $env:PYTHONPATH = "." and set thread environment variables similarly. Install research/pbc32/requirements.txt as needed. Provide the original HPT image directory separately; it is not included in this branch.

```bash
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
python research/pbc32/test32.py
python research/pbc32/bench32.py --images /path/to/hpt_data --out trials.csv --repeats 5 --decode-repeats 5
python research/pbc32/analyze32.py trials.csv --prefix analyzed
python research/pbc32/bench32.py --images /path/to/hpt_data --out followup.csv --variants base C CB CF CBF C125k C500k C1000k --files cat.jpg googlewiki.png coast.jpg monkey.png --repeats 1 --decode-repeats 1
```

All prior primary, supplemental, serial and distillation results are in results/. Follow-up results are followup.csv and followup_final_*.csv. The source files and experimental checkpoint were transferred from the tested local archive using Git blobs; root codec files remain unchanged. The research subclass retains vectorized bitstream overrides. Experimental hooks remain single-threaded per process; no production concurrency guarantee.
