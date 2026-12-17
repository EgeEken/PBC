# PBC4 refinement R1 — projected pigment and contour ink

**Decision:** PBC4_LAYERED is the new fixed research candidate, not a release or a claim of strict RD domination. Keep PBC4A selectable; retain the native resolution and algorithmic decoder architecture. The meaningful low-rate range is still the primary problem. Do not schedule below PBC3.1 Compression.

## Architecture

- Projected pigment brush (P4R1): fit the original-resolution source/canvas difference to the actual foveated bilinear and feathered synthesis operator, rather than area-average then separately smooth. Use one bounded, regularized adjoint update, followed by a local 3-pigment palette with an explicit zero. A 7-pigment variant was tested and rejected for this range. There is no alternate-region residual search.
- Contour ink: paint source-derived absolute pigments, not a residual. Use a 4-pigment grid and monotone, contrast-gated narrower interpolation at stronger *coded* transitions. Feather into the canvas. No neural or generative reconstruction. An 8-pigment smoother overwrite control was also tested.
- P4R2: replace the uniform coarse grid with a source-sharpness/coherence adaptive separable initialization. Two sixteen-bin quantized density maps cost 16 total bytes. They allocate more initialization samples along axes containing concentrated coherent source detail, with a minimum density everywhere. Source box samples are computed via a native-resolution integral image and warped cubic rendering reconstructs the native canvas. This does not cap the final working resolution.
- Layered fixed policy: retain the prior tiny learned base-budget predictor. If the four largest luminance histogram bins contain >78% of sampled source pixels, initialize with 35% of the budget and paint up to four contour ink brushes (fallback to projected fit if an ink fit has no positive gain), then use projected pigment brushes for remaining detail. Otherwise use adaptive P4R2 initialization and projected pigment brushes. This is a fixed content rule chosen from training observations, not a new successful learned router or a per-point oracle. Four-pigment ink by itself often stalls below the budget and has a quality ceiling; the projected stage is essential.
- Pigment ranks use the smallest actual representation of DEFLATE ranks, DEFLATE packed ranks or contextual rank coding. Headers, density maps, palette values and all payloads are included in measured stream sizes.
- Exact-stream speed optimization: reuse an integral image for fitting multiple grid sizes on large regions and fuse gain calculation with painting (restore the original region if the gain is nonpositive). Reuse the earlier fused interpolating additive decoder for projected brushes. All 28 retimed Layered streams reproduced the pre-optimization stream hashes.

## Small-data experiments

Original eight training images: Ducklings, Field, Monet, Mario64, Stockpoint, Eiffel, Sample2, Sample4. The whole-image router experiment added two HPT graphics, 15k_kills and ratedistortion (not evaluation images). Source and normalized native RGB hashes are in source_manifest.json. These are familiar development images, not independent external data.

- Four initial brush pilots on 3 images × 2 standard preset budgets = 24 encodes; two warped-init variants add 12 encodes. See pilot_rows.json and warp_pilot_rows.json. Projection-3 helped Flower; projection-7 did substantially worse. Pure ink improved Googlewiki C/B quality and decode time vs the previous PBC4A; pure repaint often underfilled the budget. Warped projection improved Coast C and B, but lost on Googlewiki. Warped ink was not an overall improvement.
- Train 17-parameter ridge brush router on 96 actual paired region fits, collected with two base types and two rates on the eight original training images. Leave-one-whole-image-out directional accuracy 94.8%, but ink won only 2/96 (always choosing projection yields 97.9%). The apparent accuracy is not a win. The first 11-parameter global warped-base router had 50% leave-image-out direction accuracy on 16 complete paired encodes.
- Whole-image four-policy ridge router: 20 image/rate examples across ten images; each teacher utility is complete native PSNR at the same target, not a synthetic local error. Leave-one-image-out selected-policy gain vs fixed projected pigment was -0.354 dB, with 1.228 dB average regret. Do not promote it. The 15k_kills training screenshot is an exception where fixed ink improves C by 8.17 dB over project3 at the same byte target, but on ratedistortion HQ ink loses 9.15 dB. Layering the two behaviors mitigates this stall. Training records, weights, and leave-image-out predictions are retained. The final fixed gate/35% base uses the training graphics' observations, not an oracle at evaluation time.

## Evaluation

168 successful native points (7 images × four shipped PBC3.1 presets × 6 fixed codecs), no failures; 56 successful external JPEG/AVIF points, no failures. Randomized serial codec order at each preset, two warm encodes at C/HQ and one at B/Q, three warm independent decodes, thread limits 1. Re-encode the Layered policy after exact-stream fitting optimization, with the same timing boundaries; preserve its earlier three-decode median. Native input dimensions and actual emitted bytes; no global resample at final output. No lower-than-Compression PBC4 tests. Previous development images: Googlewiki, Flower, Coast, Cat, Seagull. New to this experiment: Monkey and Sunset (12 MP), held out of model training. All are HPT, not independent external data. Python 3.12.16, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1, SciPy 1.18.1. Timing scopes in rows, preloaded/JIT-warm, metrics/size discovery/transport excluded. Hardware is the same execution host throughout; no claims from cross-host earlier archive timings. SSIM uses native output reduced to ≤1024 px only for this proxy metric; PSNR/MSE use native RGB. Native sampled gradient errors and flat-region false-edge fractions retained as diagnostic metrics, not perceptual guarantees.

### Same target bytes: native RGB PSNR difference versus PBC3.1

| Image | Compression | Balanced | Quality | HQ |
|---|---:|---:|---:|---:|
| Googlewiki | -0.61 | +0.83 | +2.74 | +5.59 |
| Flower | -0.09 | +0.40 | +0.78 | +1.29 |
| Coast | +0.57 | +0.06 | +0.50 | +0.31 |
| Cat | -0.45 | -0.01 | +0.56 | +0.03 |
| Seagull | -0.12 | -0.80 | -0.47 | +0.37 |
| Monkey | +0.87 | +1.33 | +2.23 | +1.89 |
| Sunset | -0.35 | -0.65 | -0.42 | +0.65 |
| Mean | -0.03 | +0.17 | +0.85 | +1.45 |
| Wins | 2/7 | 4/7 | 5/7 | 7/7 |

Actual bytes are equal to or below the corresponding target; this is a matched-target comparison, not every point is exactly bitrate-matched.

| Fixed policy | Mean dB vs 3.1 | Wins vs 3.1 | Mean dB vs previous PBC4A | Wins vs previous |
|---|---:|---:|---:|---:|
| Previous PBC4A | +0.228 | 12/28 | — | — |
| Projected pigment | +0.451 | 16/28 | +0.224 | 25/28 |
| Adaptive initialization + projected pigment | +0.439 | 17/28 | +0.212 | 21/28 |
| Pure contour ink | -0.191 | 6/28 | -0.419 | 7/28 |
| Layered (fixed current) | +0.608 | 18/28 | +0.381 | 22/28 |

Matched-quality bitrate estimates: log-linear interpolation of actual non-dominated bytes at native PSNR; integrate log rate ratios over observed overlap per image; no extrapolation. Mean of per-image percentage estimates: PBC4A +15.44% vs 3.1; Layered +2.95% vs 3.1, -11.86% vs PBC4A. This isn't cubic BD-rate and neither mean indicates strict dominance.

| Image | Layered vs 3.1 matched PSNR bitrate |
|---|---:|
| Googlewiki | -28.1% |
| Flower | -12.2% |
| Coast | -11.1% |
| Cat | +1.3% |
| Seagull | +27.4% |
| Monkey | -26.2% |
| Sunset | +69.6% |

Low-quality endpoints can still be worse even where interpolation favors the new curve. Sunset comparison overlap is only 21.71–23.46 dB: poor performance at low rates is real. Googlewiki HQ 25.18 dB vs 19.59 (PBC3.1) / 23.42 (prior PBC4A) at ~138 KB; Monkey HQ 38.14 vs 36.26; all other HQ points improve over 3.1, but not all over prior PBC4A. The 25% all-image matched-quality reduction goal is not met.

### Speed

Paired pixel-equivalent fit optimization: median 12.0% faster encode across 8 C/HQ cases, 2 runs each with alternate order; excludes identical learned fraction selection; first cold integral compilation was discarded and that pair was remeasured warm. Full current encoder retest includes learned allocation, all 28 exact-stream hashes passed.

Median per-preset current/3.1 latency ratio, same preset byte targets (NOT strictly matched quality):

| Preset | Encode | Decode | Encode vs prior PBC4A | Decode vs prior PBC4A |
|---|---:|---:|---:|---:|
| Compression | 2.76× | 0.92× | 0.72× | 0.97× |
| Balanced | 3.11× | 1.17× | 0.93× | 1.16× |
| Quality | 3.72× | 1.22× | 0.93× | 1.27× |
| HQ | 5.00× | 1.28× | 1.00× | 1.13× |
| All (median) | 3.47× | 1.12× | 0.91× | 1.14× |

AVIF: fresh Pillow AVIF, speed=6, 4:2:0, one thread, 1 encode / 3 decodes. Actual quality search points included in archive, search overhead excluded from each point. Of 14 C/HQ target comparisons, only two were within 0.25 dB: Googlewiki HQ (PBC4 25.18 vs AVIF 25.16 dB, 1.37× bytes and 6.18× decode latency), Monkey HQ (PBC4 38.14 vs AVIF 38.01 dB, 2.95× bytes and 4.73× decode latency). Most photo Compression targets are below the tested AVIF quality floor, so report non-overlap, not a matched-quality speed win. The AVIF gate has not been met. Existing learned-codec speed gate not remeasured in this round.

### Native visual inspection

At HQ, Googlewiki’s lettering is substantially more legible than PBC3.1, and its contours are crisper than the previous PBC4; at Compression 3.1 still preserves more recognizable letter forms. Flower C still has conspicuous dark halos and vertical streaks surrounding petals; Layered's edges are sharper than previous PBC4 but the surrounding defocus has not been cleanly protected. HQ flowers have smoother backgrounds than the PBC3.1 blocky texture, yet some dark outlines persist. Coast sampled sky remains smooth across all three codecs; its blur/color gradations are imperfect and this crop alone cannot establish foreground fidelity. Sunset C loses the small people and specular wave detail across codecs; the new brush creates some vertical smearing. HQ Layered improves broad silhouette and water texture relative to 3.1, but actual detail is still missing. No universal perceptual quality win. The HF Experimental tab provides lossless native reconstructed PNGs on demand, guarded by source and RGB hashes; no standalone HTML or downsampled JPEG report.

## Reproduction and follow-up

The HF adapter carries the identical executable files refine.py, warped.py, refine_model.json and registry changes; stable PBC3.1 and benchmark SQLite are unchanged. The research branch contains the initial and optimized refinement sources, pilot and training measurements, source manifest, serial measurements, external points, refreshed current point timing, paired speed trials, per-image summary, and AVIF match coverage. No large bitstreams or reconstructed images in Git; use actual registry encoder/decoder and source hashes. In a disposable checkout, use the HF branch as `hf_exp`, symlink its hpt_data as `data`, put these scripts in `refine4`, PYTHONPATH=hf_exp, and set OMP/OPENBLAS/NUMBA/MKL threads to 1. Run bench.py, external.py, analyze.py, merge_archive.py. The research speed trial used refine_initial.py as refine.py and the optimized implementation as refine_speed.py; use a disposable package copy to repeat it. The final archive contains 631 measured points across seven images, including previous sweeps and the new experiment.

Next priority: replace broad brush overpainting near optically blurred backgrounds with genuinely localized source-contour/edge-support masks and separate edge-side pigments; allocate sparse native detail based on learned downstream gain instead of immediate local SSE alone. Reduce repeated full-area painting and palette fits, preserve the native path, and retest compression/balanced on difficult photos rather than optimizing only HQ. The new layered heuristic is a useful control; do not train on evaluation images, and require per-image RD and perceptual integrity before promotion. Reject any scheme that trades off low-rate quality for HQ only.

HF adapter commit: `3f2cf527abf1bd4e4ef92d074add48c09b0c6fd6` (not deployed to the Space by this research run).
