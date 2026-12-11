# PBC3.2 round 4 — exact reconstruction with faster decoding

Baseline: GitHub 3.1.2 commit 8245f239f22fa0bcbadb884557ee373b85fdfb78, original learned checkpoint Git blob df8ea77d1c804c8fad35ecb6e3cd0e0267300081. Original 20 HPT images, all four shipped presets. AMD EPYC 9V74, Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1, OpenCV 4.13.0. Three concurrent single-threaded workers, shuffled codec order, warmed JIT/checkpoint, disk I/O, verification and metric calculation excluded. Initial final sweep 800 configurations (1 encode, 2 decodes); zero-shortcut follow-up 400 configurations (2 encodes, 3 decodes); median times per case. Both baseline sweeps reproduced prior 80 file sizes and MSE exactly.

## Final zero-shortcut sweep

| Variant | Mean bytes | bpp | MSE | PSNR | Encode ms | Decode ms | Same pixels / 80 | RD wins / 80 | Four-axis wins / 80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 41991.24 | .270062 | 182.051 | 27.670 | 395.148 | 65.140 | 80 | 0 | 0 |
| zero_exact | 30848.53 | .202383 | 182.051 | 27.670 | 239.350 | 41.955 | 80 | 80 | 65 |
| zero_cv | 30848.53 | .202383 | 180.367 | 27.701 | 224.472 | 27.400 | 8 | 77 | 67 |
| zq64 | 25964.59 | .177370 | 182.609 | 27.551 | 255.853 | 27.020 | 0 | 31 | 26 |
| zq100s | 30277.49 | .191311 | 168.148 | 27.881 | 263.176 | 27.642 | 0 | 57 | 50 |

zero_exact: aggregate byte reduction 26.54%, mean paired file-size reduction 24.49%, ratio-of-means encode -39.43%, decode -35.59%, mean paired encode -39.34%, decode -23.27%. All 80 files smaller and pixel-identical. All four presets lower mean encode and decode latency. Four-axis wins are observations, not significance tests. zero_cv uses OpenCV cubic interpolation and is NOT pixel-identical; PSNR slightly better on average. zq64 reduces total bytes 38.17% but PSNR falls 0.118 dB. zq100s improves average PSNR by 0.211 dB, but not every case. Matched-PSNR log-rate estimates on per-image Pareto frontiers: zero_exact -23.84% (100% mean PSNR-span overlap), zero_cv -25.40% (99.6%), zq64 -30.48% (91.5%), zq100s -33.49% (83.6%); corresponding interpolated encode changes -39.69%, -42.29%, -33.63%, -35.05%; decode -28.22%, -52.10%, -51.57%, -52.77%. These are not exact equal-quality trials. zq64 and zq100s achieve 40% reduction with no lower MSE quality or slower measured encode/decode on 3 and 5 cases respectively (7 distinct cases). No fixed variant meets the requested 40% average exact/equal-quality target.

## Changes

- ExactOutput: separable integer cubic upsampling using Pillow-equivalent coefficients, Numba compiled loops. RGB path only; RGBA and unsupported cases fall back to Pillow. Exactness verified on this Pillow version, not all platforms.
- FastContext: two-level EMA probability adaptation with gradient/rank contexts and shrinkage toward coarse contexts, bitwise range coding.
- ZeroContext: code the zero prediction-error event directly, skip remaining symbol decisions if zero, otherwise encode truncated binary tree. On 80 captured patch streams with grids >=256 symbols and <=6 bits, sum of selected raw-or-coded payload sizes dropped 2441474 -> 2410894 bytes; isolated coder times 518.52 -> 439.38 ms encode and 790.13 -> 458.37 ms decode (one screening measurement, excludes metadata/outer LZMA).
- QuantMixin: rate-penalized residual quantization from seven candidates (nearest, predictor, zero, left, up, nearest +/-1), approximate conditional entropy cost, preset-dependent lambda scaled by cell area. zq100s also sharpens working image and shifts learned q. No retrained checkpoint. Quality may regress on individual images.
- First screening exports were incomplete and excluded from final sweeps.

## Bound diagnostic

80 fixed baseline patch streams: 15,478,830 quantized symbols, 8,131,019 raw packed grid bytes. Target for 40% aggregate file-size reduction is 2,015,579.4 bytes. Best tested per-patch empirical categorical entropy conditioned on local left/up rank pairs was 2,174,887 bytes, excluding metadata and probability-table cost. This is the fitted-model ideal code length for a specific local context family, not a universal lower bound. Richer models, cross-patch/canvas prediction or changed residual representation can breach it.

## Reproduction

Run from repository root with root on PYTHONPATH. Install numpy, numba, Pillow, pandas, opencv-python-headless. Use original checkpoint from repository root. Supply dataset independently. The round4 scripts resolve their sibling modules first. To reproduce captured-stream diagnostics, see capture.py (paths need adaptation) and bound4.py. Only deserialize locally generated trusted capture pickle files.

```bash
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
python research/pbc32/round4/test_round4.py
python research/pbc32/round4/bench32.py --images /path/to/hpt_data --out trials.csv --variants base zero_exact zero_cv zq64 zq100s --repeats 2 --decode-repeats 3
python research/pbc32/round4/matched_time.py trials.csv
```

340 additional checks passed (144 entropy round trips, 100 exact-resize comparisons, 96 end-to-end RGB/RGBA, bias, LZMA, warmup and progressive comparisons). No independent holdout, peak memory measurement, serial timing confidence intervals, cross-platform exact resize validation or hostile-stream hardening. Module-level override research code remains unsuitable for concurrent production encoding within a process. Format v16 for zero_exact, v17 for zero_cv and quantized variants; separate decoder dispatch and backward compatibility integration required. Root codec and live Space unchanged. Additional exploratory data in downloadable round4 archive.