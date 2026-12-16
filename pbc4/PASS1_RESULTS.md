# PBC4 pass 1 — measured results (2026-12-16)

**Decision:** Continue the native multiscale representation. The first fixed allocation reference has already removed the 3.x fidelity ceiling and has promising JPEG RD on some inputs, but it does not yet broadly dominate JPEG or meet the AVIF RD/speed gates. Do not train a model yet. Improve decoder bandwidth and the representation/entropy/allocation first.

## Provenance

- Tested source `e710c476ce50cfdfa68a53b8c44bb1193df167ca` (`pbc4.0`). [Successful GitHub Actions run](https://github.com/EgeEken/PBC/actions/runs/49838098999) / [full result artifact](https://github.com/EgeEken/PBC/actions/runs/49838098999/artifacts/17019282836), 72,942,930 bytes; digest `sha256:a20a94405323b08862b6d0728ea59dadfd6c287ce0995bedf23222088f91f0fd`. Artifact expires 2026-12-30. Extract and open `visuals/index.html`; contains native lossless PNG comparisons, source, measured-rate nearest JPEG/AVIF, zoom/pan/wipe and native RGB SSIM. Six PBC operating-point comparisons over three source images. Original benchmark artifact contains full CSV with bitstream/decoded hashes, failed-attempt JSON, metadata, summary and visuals. No visual inspection claimed: the selected local environment failed startup; GitHub Actions produced and verified the image pixels, but the images could not be visually reviewed here.
- AMD EPYC 9V45 Linux hosted runner; Python 3.11, NumPy 2.2.6, Numba 0.61.2, Pillow 11.3.0, libavif 1.3.0, Pillow reports JPEG ABI 6.2. Two timed repetitions per point, per-point median. PBC4/AVIF encode requested one thread; BLAS/Numba thread environment limited to one. Pillow AVIF decoder backend/thread defaults were not explicitly pinned, so these are preliminary comparisons, not the optimized dav1d/equal-thread gate. Warmed small fixture; bytes-only encode and native RGB decode. Disk loading, metrics and PNG writing excluded. No peak-memory, p95, fresh-process decode or CPU affinity test.
- All five intended HPT originals available with no fallback, 0.20 to 12.01 MP and 30.0 MP total. [Input hashes and dimensions](pass1_metadata.json). 135 configurations (65 PBC4, 35 JPEG, 35 AVIF), 270 timed encode/decode pairs; zero failed rows; all repeated encodes verified byte-deterministic. All five test groups passed including lossless roundtrip, lifting, entropy, prefixes and malformed inputs. Step 1 reconstructs all five source RGB arrays exactly. RGB8 only; no alpha test.
- Native source resolution for each codec, no externally downsampled baseline. JPEG optimized 4:2:0, AVIF q0/5/15/35/60/85/95 speed 8 4:2:0, PBC4 YCoCg-R full-resolution chroma. JPEG q1/5/15/35/60/85/95. Different chroma sampling especially affects text; future JPEG/AVIF 4:4:4 and stronger JPEG encoders are mandatory before broad comparisons. PBC3.1.3, HTJ2K/JXL and learned-codec controls not yet run here.

## Native RGB PSNR curves

Rate ratios integrated piecewise-linearly in log actual bytes over each measured common per-image PSNR interval. No extrapolation; lossless PBC excluded from integration; not direct matched encodes or universal strict dominance; compare overlap as shown. Scaled vs uniform is a three-point preliminary control; very narrow overlap for smooth photographs.

| Source | PBC4 rate change vs JPEG | JPEG overlap (dB) | Rate vs AVIF | AVIF overlap (dB) | Scaled vs uniform allocation | Allocation overlap (dB) |
|---|---:|---:|---:|---:|---:|---:|
| ratedistortion.png | +18.4% | 23.05–34.77 | 2.10× | 23.00–34.89 | -14.4% | 24.53–41.55 |
| googlewiki.png | -6.9% | 17.71–25.23 | 1.89× | 16.78–25.26 | -24.9% | 20.04–38.15 |
| flower.jpg | -36.7% | 31.33–44.52 | 2.19× | 31.33–44.52 | -89.3% | 31.33–36.48 |
| cat.jpg | +9.8% | 23.00–41.91 | 2.79× | 24.32–43.95 | -68.0% | 22.94–35.49 |
| coast.jpg | -19.7% | 32.50–44.59 | 3.43× | 32.50–44.59 | -95.4% | 32.50–36.45 |

Equal-image geometric mean ratio: 0.907× JPEG (~9.3% lower), 2.420× AVIF (~142% higher). This is an exploratory summary across differing quality intervals and five development sources, not a population-wide result. Of 40 scaled lossy PBC4 points, 13 dominate at least one sampled JPEG point, 11 are dominated by at least one; 1 dominates at least one AVIF point, 27 are dominated. Other points may be above/below measured support or tradeoffs. These counts are not point-by-point matching or empirical "win rates."

13 actual JPEG pairs within 0.5 dB: geometric mean PBC4/JPEG encode and decode latency ratios 7.32× and 3.88×. 12 AVIF pairs within 0.5 dB: 0.543× encode, 1.643× decode, and 2.559× rate (PBC4 often faster than AVIF encode but not better RD). Sparse actual settings and small quality gaps affect comparisons. Small-image AVIF decode ratios can be below one; photos generally exceed one. Full AVIF gate not passed.

Examples of actual measurements:
- Flower step 64 vs JPEG q35: 0.534× the bytes at −0.278 dB; step 32 vs JPEG q60: 0.816× bytes at −0.416 dB. Against AVIF q60, step 32 costs 2.38× bytes and 2.69× decoding time at −0.479 dB.
- Cat step 512 vs JPEG q1: 16,839 vs 76,191 B, 22.94 vs 23.00 dB, 179.7 vs 19.2 ms encode, 83.9 vs 22.2 ms decode. A useful near-quality low-rate signal without working-resolution cap, not strict dominance.
- Coast step 512 delivers 14,289 B, 0.00952 bpp, 32.50 dB; JPEG q1 is 75,722 B / 24.25 dB (strict RD win), but AVIF q0 is 6,920 B / 29.01 dB (not rate/quality matched). Coast step 64 vs JPEG q35: 0.685× bytes at −0.442 dB; vs AVIF q35: 3.295× bytes at +0.427 dB, 1.875× decode time.
- Googlewiki step 128 vs JPEG q85: 0.534× bytes at −0.200 dB. Source text/chroma matters; JPEG 4:4:4 control still needed.

## Quality range and extreme rate

| Image | MP | LL-only bytes / PSNR | Step 512 bytes / PSNR | Step 512 bpp | Step 512 enc/dec ms | Step 4 PSNR | Step 1 lossless bpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| ratedistortion.png | 0.20 | 194 / 18.75 | 3,349 / 21.45 | 0.13428 | 3.4 / 1.5 | 52.46 | 2.576 |
| googlewiki.png | 0.66 | 420 / 14.13 | 14,151 / 16.78 | 0.17128 | 10.8 / 5.4 | 48.80 | 8.536 |
| flower.jpg | 8.53 | 4,647 / 22.74 | 15,151 / 31.33 | 0.01422 | 200.8 / 110.7 | 44.52 | 10.087 |
| cat.jpg | 8.53 | 2,934 / 19.77 | 16,839 / 22.94 | 0.01580 | 179.7 / 83.9 | 44.45 | 11.335 |
| coast.jpg | 12.01 | 4,570 / 27.27 | 14,289 / 32.50 | 0.00952 | 300.6 / 154.1 | 44.59 | 9.517 |

Step 512 still codes actual detail bands if nonzero; base-only is a distinct valid coarse preview at step 128. It is not equivalent to PBC4 removing source information from the codec. The low-rate native output currently takes roughly the same decode time as the LL-only stream on photographs, because inverse synthesis and full-size memory traffic are present even without detail coefficients. Step 1 exact reconstruction and 44–52 dB lossy high-quality points show the capacity to exceed the old working-resolution ceiling, not competitive high-quality compression.

## Recommendations for pass 2

1. Profile full decode on sparse/dense 12 MP streams (entropy, allocation, band scatter, inverse lifting, color conversion, output). Current 12 MP Coast base-only decode 154 ms, scaled step 512 154 ms, lossless 328 ms; inverse/output work needs attention before model training. Optimize exact-pixel path (smaller intermediate dtype where verified safe, eliminate 64-bit dequant/copies, row/strip fusion, multithread parity, zero-band fast path). Benchmark against explicitly pinned libavif/dav1d and measure memory; do not lower resolution.
2. Keep scale-aware quantization; the simple frequency-aware step schedule already strongly improves over uniform. Add smaller independently coded coefficient groups and real per-group RD/precision choices; quantify mode/header tax and maintain progressive semantics. Replace or augment DEFLATE with fast static contextual run/level coding only against measured baseline. Test 9/7 or alternative Laplacian / local DCT to fix poor texture representation; compare 4:4:4 baselines and strong JPEG/JXL/HTJ2K.
3. Recover low-rate details without blocky/ringing blur. Extend the viewer to lowest-rate and matched-quality comparisons, include PBC3.1.3 as visual control and obtain actual visual feedback. Keep native-resolution pixel comparisons and RGB/SSIMULACRA2 or another perceptual metric. RD alone is not the visual gate.
4. Then evaluate offline content-adaptive allocation, and only train a compact encoder policy if its teacher improves completed-file RD at appropriate speed.

[Log-derived numeric CSV](pass1_rows.csv) preserves all 135 printed measurements (complete output/hash CSV remains in the artifact). [Integration details](pass1_analysis.json) contain pair counts, rate ratios and common intervals. No production code/deployment/recovered benchmark was modified.
