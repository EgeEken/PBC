# PBC4-A / shape experiment (2026-12-17)

This is an isolated research bitstream (P4B1), not a replacement for PBC3.1 or HF. The current best fixed painting codec remains P4A3's foveated palette brush with the learned initialization budget (8 training images, 24 ridge coefficients). Select one policy across all evaluation images, not a per-rate oracle.

## Geometry

- Straight tapered ribbon: native residual mapped into stroke coordinates, two cross-sections with quantized endpoints, 6 parameter bytes plus mode. Horizontal/vertical orientation from source residual covariance.
- Curved ribbon: same intrinsic approach with five cross-sections; 12 parameter bytes. Feathered support; variable-width, possibly bent, native-resolution stroke.
- Soft stencil: 8×8 2-bit source-derived opacity, weighted sample estimation, 18 parameter bytes including foveation center. Support may be disconnected or concave.
- Router: source residual concentration and anisotropy select a shape before coding; retains prior rectangular foveated brush when neither criterion fires. No additional model or alternate-region residual search.
- All preserve native-size progressive canvas, original palette/context coding, learned base allocation and region proposals. Geometry overhead included in full measured stream. No global working resolution ceiling.

## Results

119 new encodes/decode measurements, zero failures: 27 each of straight, curved, stencil and router, and 11 additional learned-budget control points at extreme/extended rates. Five development images (Googlewiki, Flower, Coast, Cat, Seagull) are excluded from the prior model training but are familiar research data, not independent test data. Fixed-policy selection uses 16 PBC3.1 preset byte targets (four each for Googlewiki/Flower/Coast, two each for Cat/Seagull). Mean native RGB PSNR difference at same target, actual emitted bytes differ. RGB SSIM calculated after shrinking to ≤1024 px.

| Policy | Mean PSNR vs learned-budget foveated | Wins / 16 | Mean PSNR vs 3.1 |
|---|---:|---:|---:|
| Foveated learned budget (current) | 0 | – | +0.122 |
| Shape router | -0.058 | 6 | +0.064 |
| Curved ribbon | -0.208 | 3 | -0.086 |
| Straight tapered ribbon | -0.222 | 5 | -0.100 |
| Soft irregular stencil | -0.381 | 1 | -0.259 |

Straight and curved ribbons show small positive results in Flower's low/mid budgets, but lose badly on dense text at higher rates: e.g. Googlewiki 4× HQ 31.52–31.75 dB versus control 37.44 dB at similar rates. Coast 2× HQ router 35.382 dB / 51,396 B vs control 35.098 dB / 52,274 B; straight ribbon Flower 2× HQ 35.471 dB / 58,540 B vs control 35.339 dB / 59,105 B. Not universal wins. Router used 231 rectangular, 192 ribbon and 130 stencil brushes, counted across all 27 streams.

Native crop inspection: Googlewiki 3.1 preserves greater text legibility at compression; ribbon/stencil variants blur letters. Flower native petal edges show straight-ribbon stepping despite small RD improvement. Coast has smoother backgrounds than the PBC3.1 patch boundaries in inspected crop, but the foreground silhouette remains blurry. No clear perceptual quality win established.

Warm serial single-thread native RGB decoding: current PBC4 is faster than nearest-PSNR AVIF only on Coast compression among the six reported comparisons. The router is slower than AVIF in five of six; at high quality costs extra time. AVIF comparisons are nearest measured PSNR, not exact matched. The target decode-speed gate and strict JPEG RD domination remain open. No encode speed claims from concurrent measurements.

24 synthetic roundtrips passed (four policies, three dimensions incl. transposed, two budgets): identical final encoder-vs-decoder YCbCr canvas hash; checks for dimensions, complete-stream byte caps, truncated/bad-magic rejection. All decoded full-resolution native WebP viewer assets hash-verified against measured RGB. No HF deployment.

## Next steps

Do not replace the foveated control with the shape router. The problem is detail reconstruction within the support, not only the support geometry. Test edge-following strokes with separately coded color on each side of a contour (not smooth residual overspray), with native direction fields and sparse line/glyph operations. Preserve a minimal geometric brush primitive for textured areas; use a small-data learner to predict when a contour brush is worth its overhead. Fast integer incremental scan conversion is required. Add independent high-resolution natural images and text images. Re-evaluate the speed gate with actual quality match. No blanket reduction in working resolution.

## Reproduction

The experimental script imports the existing pbc4/brush_a modules (macro, fast, entropy, budget, bench) through PYTHONPATH. bench_shapes.py accepts original image directory, prior brush measurements JSON, existing learned budget.npz and output directory. Set BLAS/OpenMP/Numba threads to one. test_shapes.py needs the same modules. measurements.csv retains actual bytes, metrics, timers, hashes, per-shape brush counts; summary.json records selection; timing.json contains serial decode trials. The offline report generator expects the same prior benchmark/stream staging directories (brush4/run, rd4/run, data) and places shape outputs under shape4/run. Its viewer template and dashboard sources are included, but native image/bitstream assets are not committed to Git. The distributable ZIP includes the complete offline viewer, raw new measurements with events, CSV and timings. Prior data is frozen, and no baseline codec was changed.
