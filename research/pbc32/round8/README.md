# Round 8 — internal PBC3.2.4

**Selected release candidate:** FastProxyPacked in candidate8.py. Optional FastProxyMulti for three-worker latency mode. Both produce the identical v16 bytes and reconstruction as Round 7 FastProxy. Public name PBC3.2. LZMA remains disabled for encoding; retain legacy decoding.

## Validation

AMD EPYC 9V74, Python 3.13, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1. All 20 HPT images and four presets; 480 variant/image/preset configurations, three independently timed encodes and decodes each (1440 pairs), serial cases, randomized variant order, warmed JIT, exclude input loading and quality metrics. BLAS/OpenMP threads=1, Numba pool=3; single-thread variants invoke serial kernels only. Mean of per-case median times. All 80 baseline size/MSE pairs reproduced Round 7.

| Variant | Encode ms | Decode ms | Mean bytes | MSE | PSNR | Identical files/pixels |
|---|---:|---:|---:|---:|---:|---:|
| FastProxy | 94.3238 | 33.6637 | 21952.10 | 171.8491 | 28.2097 | baseline |
| FastProxyPacked | 78.6695 | 33.2373 | 21952.10 | 171.8491 | 28.2097 | 80/80 |
| FastProxyMulti | 55.6915 | 25.6853 | 21952.10 | 171.8491 | 28.2097 | 80/80 |
| Packed without preview | 55.7617 | 33.2001 | 21952.10 | 171.8491 | 28.2097 | 80/80 |
| Multi without preview | 42.8311 | 25.9674 | 21952.10 | 171.8491 | 28.2097 | 80/80 |
| Reduced shortlist | 75.4308 | 33.6987 | 22142.51 | 171.6174 | 28.2260 | 60/80 |

Packed: -16.60% encode, -1.27% decode (small, likely timing noise), 79/80 faster encode. Multi: -40.96% encode, -23.70% decode, 80/80 faster encode, uses additional CPU. Without preview -40.88%/-54.59% encode respectively, versus original preview-inclusive baseline. This is a separate API mode, not a like-for-like benchmark. All exact variants total 1,756,168 bytes, mean bpp .161483. Reject shorter shortlist (two MSE regressions, +.87% aggregate bytes). No new cross-codec comparisons.

Nine additional local images (8 packaged scikit-image samples and one synthetic RGBA/text image), four presets and two repetitions, base/packed/multi: all 36 paired cases per exact variant byte/pixel identical. Mean encode 55.26/40.65/30.99 ms and decode 13.35/13.19/12.84 ms. Some images previously used in project research, so supplemental regression coverage, not an independent holdout.

## Changes

Histogram-based quantization SSE, fused histogram/energy/extrema/clipping, palette mask from occupied histogram bins, reused F-mode residual image, bounded palette/LUT cache, contiguous channel processing, deferred index materialization for shortlisted brushes, direct exact range encoding without mutable encoder hook, preserved patch order, memoryview to Pillow for exact resized RGB. Optional channel parallelism and parallel fixed-point output resampling. Preview=False with compute_final_mse=False skips final reconstruction and returns result.image=None. No new representation, model training, working-resolution schedule or format. Deterministic encoder, not neural.

## Memory

Separate warmed-process sampled RSS, 1ms polling, 3 HQ images x 5 variants x 3 reps. Median field.jpg RSS peaks: base 343.72 MiB; packed 346.66; multi 403.95; packed bytes-only 268.96; multi bytes-only 318.12. Includes interpreter, JIT, input, and allocator retention; not exact allocation peak. Multi field HQ CPU time 220.68 ms versus packed 147.48 ms, wall time 110.07 versus 142.76 ms (separate instrumented sweep). Default to single-thread for resource-constrained hosts; report threads and preview settings when benchmarking.

## Release integration

Candidate source Git blob 99534cfe9c1fad5ce18cdd14f48cfc79ad4b8eb5 verified against tested code. Add root, round4, round6 and round7 to PYTHONPATH. Import FastProxyPacked or FastProxyMulti. Use the same shipped PBC3Config presets, existing v16 decoder. Full standalone archive PBC32_round8.zip contains source, runners, raw timing trials, manifests and logs.

Do not deploy the research class directly. It still inherits mutable decoder entropy hooks and old compress_stream, does not support warmup or arbitrary custom q, and lacks comprehensive malformed-stream hardening. Integrate with the Space's existing explicit hooks, preserve v0/LZMA decoding, progressive previews and old benchmark rows. Retain fallback for unsupported configurations, test production integration and genuine holdout/perceptual quality. Main and live Space unchanged. No claim of production release.
