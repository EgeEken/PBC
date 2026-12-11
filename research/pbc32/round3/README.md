# PBC3.2 round 3 — contextual entropy coding

Baseline: PBC3.1.2 commit 8245f239f22fa0bcbadb884557ee373b85fdfb78, original learned checkpoint Git blob df8ea77d1c804c8fad35ecb6e3cd0e0267300081. All 20 HPT images, four shipped presets. AMD EPYC 9V74, Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1. Three concurrent single-threaded workers; randomized variant order; JIT/model warmed; disk I/O, metric calculation and verification excluded from timings. Final native sweep: 400 configurations, three independent encodes and decodes each; per-case median timings. Each repeated encode returned identical bytes and independent decoding matched encoder reconstruction. All 80 baseline size/MSE pairs exactly reproduced prior HPT results.

## Final repeated full-HPT sweep

| Variant | Mean bytes | Mean bpp | MSE | PSNR dB | Encode ms | Decode ms | Mean paired size change | Mean paired encode change | Mean paired decode change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 41991.24 | .270062 | 182.051 | 27.670 | 377.860 | 64.165 | 0% | 0% | 0% |
| nativeexact | 41991.24 | .270062 | 182.051 | 27.670 | 286.385 | 64.813 | 0% | -24.62% | +0.67% |
| nativerange | 31977.40 | .210445 | 182.051 | 27.670 | 260.546 | 75.568 | -23.96% | -31.32% | +29.19% |
| nativehybrid | 32423.58 | .212066 | 182.051 | 27.670 | 267.574 | 73.415 | -23.33% | -29.44% | +28.04% |
| nativehybrid500fit | 36830.05 | .204823 | 163.886 | 27.843 | 301.177 | 81.475 | -10.72% | -18.90% | +36.24% |

Exact variants: 80/80 pixel-identical reconstructions. nativeexact also byte-identical 80/80. Both native entropy variants smaller on 79/80. Nativerange total 2,558,192 bytes vs 3,359,299 (-23.85%). Ratio-of-means encode -31.05%, decode +17.77%; paired percentage means are different statistics. Sole nativerange size regression ratedistortion.png compression 6926 -> 7002 bytes. Observed four-axis Pareto wins: nativeexact 42/80, nativerange 7/80, nativehybrid 12/80, nativehybrid500fit 1/80. Not significance-tested.

### Matched-PSNR exploration

| Variant | Rate delta | Encode delta | Decode delta | Mean base PSNR span overlap |
|---|---:|---:|---:|---:|
| nativerange | -23.85% | -31.25% | +20.37% | 100% |
| nativehybrid | -23.28% | -29.81% | +19.78% | 100% |
| nativehybrid500fit | -30.22% | -21.95% | +30.05% | 70.4% |
| range650fit (single-repetition screening) | -33.75% | -16.17% | +44.15% | 66.4% |

Equal-PSNR rate and time estimates integrate log ratios over the common per-image PSNR interval. Higher-resolution comparisons are not exact quality matches or full-range guarantees. Same-quality exact control measurements are the stronger result.

## Algorithm

Preserve original RNG, box order, checkpoint and patch decisions for ExactSearch variants. Incremental error cache plus fused Numba histogram feature extraction avoids sorting residuals to compute percentiles/unique counts. Native bit packing preserves format and accumulator state.

Entropy codec sorts palette indices into deterministic value ranks, uses median-edge spatial prediction, maps cyclic rank residuals to zigzag symbols. Five gradient buckets and four predictor rank buckets form 20 contexts. Binary prefix counts adapt deterministically; local estimates are shrunk toward global prefix distribution via eight pseudo-observations. Byte-normalized range coder uses Numba. No neural decoder or decoder training.

Hybrid compares 5/20-context static rANS payloads and chooses rANS if no more than 5% larger than adaptive range payload. Frequency tables normalize to 1024. Small grids use range or raw fixed-width mode. Outer LZMA remains. Experimental formats: explicit palette v5, bit arithmetic v6, byte range v7, static/hybrid rANS v8. The nativeexact v0 path remains compatible. Experimental decoders do not automatically accept every older format; use corresponding class. Prototype global overrides are not concurrency-safe within one process, input parser is not hardened for hostile streams, peak memory unmeasured.

Higher-resolution variant nativehybrid500fit uses 500K cap, vectorized proposals, 65% patch budget, q shift -0.05, projected residual fitting and hybrid entropy. HPT is a development set; no independent holdout validation. No changes to released root codec or hosted deployment.

## Reproduce

From repository root, add root and research/pbc32 to PYTHONPATH. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1. Use original checkpoint in current directory and supply HPT dataset separately.

```bash
export PYTHONPATH=.:research/pbc32
python research/pbc32/round3/test_round3.py
python research/pbc32/round3/bench32.py --images /path/to/hpt_data --out trials.csv --variants base nativeexact nativerange nativehybrid nativehybrid500fit --repeats 3 --decode-repeats 3
python research/pbc32/analyze32.py trials.csv --prefix analyzed
python research/pbc32/round3/matched_time.py trials.csv
```

964 additional regression checks passed: 100 exact feature vectors, 192 entropy round trips, 576 native packing/offset comparisons, 96 end-to-end RGB/RGBA, bias, LZMA, warmup and progressive comparisons. The full standalone archive with 3,120 configurations and raw timing trials is PBC32_round3_entropy.zip, attached in the conversation. The committed summary reports the final measurements; the archive contains raw CSVs.
