# Round 9 — PBC3.2.5 learned-policy experiments

Baseline Round 8 FastProxyPacked (blob 99534cfe9c1fad5ce18cdd14f48cfc79ad4b8eb5). All 160 baseline HPT/previous 20-image evaluation pairs match recorded release-validation compressed SHA256 and MSE. All encoders use original 125/200/250/320K schedule, v16, no LZMA. Independent FastProxyPacked decoding verified against encoder preview; preview omitted for bytes-only tests. No decoder changes.

## Training

1648 states from 82 image instances and 25 local source groups (scikit-image, Gradio). 19 groups/1288 states train; six groups/360 states validation. Neither HPT nor previous 20-image evaluation set used for training/validation. Mixed baseline and exhaustive greedy teacher trajectories. Each allowed action evaluated with actual serialized patch bits plus clipped working-canvas SSE. Teacher exact/local proxy agreement 89.32%. No global sequence optimization. 14 action rankers (linear, 2/4/8/16/32 hidden units, 8x8; hard proxy labels or soft regret targets), 5 cell-size classifiers, 5 reduced-feature confidence gates, 24 distinct trained networks plus threshold copies. NumPy/Numba inference; PyTorch training.

## Benchmarks

2960 configurations and 4080 timed encode/decode pairs over seven sweeps. AMD EPYC 9V74, Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1. Randomized variant order; JIT warmed; single-thread codec calls. Direct/cell screens one repetition, confidence-gate and bound sweeps two repetitions, separate pinned cores where coexisting; four-image bytes-only sweep three repetitions. Preview included except bytes-only sweep. No timing significance claim. Matched values integrate log ratios over overlapping per-image PSNR support, no extrapolation.

| Variant | HPT matched rate | HPT matched encode | Previous evaluation matched rate | Previous evaluation matched encode |
|---|---:|---:|---:|---:|
| proxy_h2_k1 (144 parameters) | +6.97% | -22.25% | +2.30% | -27.51% |
| proxy_h4_k1 (262) | +6.82% | -20.45% | +3.02% | -27.82% |
| proxy_h8_k1 (498) | +7.00% | -22.61% | +8.71% | -29.26% |
| proxy_h32_k1 (1914) | +9.65% | -21.97% | +5.17% | -30.60% |
| proxy_h8_k2 | +3.85% | -4.46% | +1.10% | -7.38% |
| exact_h8_k1 | +8.79% | -23.71% | +6.53% | -26.83% |
| exact_h8_k2 | +5.82% | -10.33% | +3.88% | -10.24% |
| exhaustive teacher | +2.46% | +168.44% | -2.25% | +188.58% |

Cell-only prediction preserves RD but small speed gain. 81-parameter model HPT +.20% rate/-1.09% encode, 79/80 byte-identical; 157-parameter two-cell shortlist +.03%/-5.62% (58/80 identical).

### Confidence gate (16 input features)

| Variant | Params | HPT rate | HPT encode | Evaluation rate | Evaluation encode | Exact streams HPT/eval |
|---|---:|---:|---:|---:|---:|---|
| fast_h1_c90_k1 | 69 | +.18% | -1.75% | -.27% | -6.68% | 75/80, 75/80 |
| fast_h2_c90_k1 | 112 | +.11% | -2.88% | -.04% | -3.48% | 76/80, 77/80 |
| fast_h8_c95_k1 | 370 | -.15% | -3.73% | -.33% | -5.29% | 72/80, 71/80 |
| fast_h8_c98_k1 | 370 | -.07% | -2.08% | -.37% | -6.28% | 77/80, 77/80 |

Matched overlap 99.6-100%. HPT 80.216 -> 77.274 ms at original labels for 95% eight-unit gate; previous evaluation 66.858 -> 64.634 ms. Mean PSNR falls .006/.007 dB. One-hidden-unit network 16->1->26, 276 B FP32 parameters (2856 B NPZ including normalization and metadata). No confidence guarantee outside validation.

Exact deterministic header bound: skip if SSE <= lambda*(112+channel_bits+mask_size). HPT all 80 streams identical, mean encode 79.535->79.489ms (no meaningful change). Four-image bytes-only (3 reps): base 55.732ms, bound 54.251, one-unit gate 52.678, eight-unit 95% gate 51.663, eight-unit 98% gate 52.557. Both eight-unit gates identical 16/16 subset only.

## Decision

Keep 3.2.4 deterministic release candidate. Direct neural prediction trades RD for ~20-30% faster encoding; confidence gates preserve mean RD but yield only ~2-7% improvement, not enough to justify added dependency and per-image output changes. No deployment or main modification. Training sample small, reused evaluation sets, no fresh independent photographic holdout, perceptual/memory or production integration tests. Full Round 9 source, 24 trained weights, feature dataset, training scripts, raw trials, manifests and logs in downloadable PBC32_round9.zip attached in conversation; this commit records findings only.
