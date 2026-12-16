# PBC4 pass 1 — full RD comparison (2026-12-17)

**Decision:** retain Pass 1 as a fixed multiscale wavelet control, not as the chosen PBC4 architecture. The original PBC smooth initialization and encoder-directed spatial refinement are research hypotheses worth preserving. Pass 1 has no learned/probabilistic brush selection or source-dependent iterative refinement policy. It is not a speed-gate or JPEG-domination success.

## Method and coverage

421 successful real encodes/decodes, no failed attempts, on the same three Pass 1 HPT source images (metadata includes original file and EXIF-normalized RGB hashes). PBC3.1 is the canonical 3.1.3 pixel-exact v16 implementation from hf-space: all ten source blobs matched that revision and the learned filler checkpoint hash matched the repo LFS pointer. PBC4 source Git blob 5aa4a5efcc3bbd274159563854bb5e1ad97df3ac, unchanged. Native RGB PSNR, RGB SSIM at <=1024px (Lanczos; explicitly a proxy, not native SSIM), complete bitstream size. Timings are a concurrent exploratory single pass, not comparable performance validation.

- 306 main points: 20 PBC3.1 (4 shipped presets + 16 patch-budget overrides), 41 PBC4 (25 quantizer steps including lossless and 16 coarse LL-only prefixes), 20 JPEG and 21 AVIF per image.
- 11 extra PBC4 rate probes for the shipped preset comparisons; all 12 are within 2.5% actual byte size.
- 63 additional AVIF encodes with libavif 1.3.0 due to 1.4.2's different low-quality bitrate floor. Both decoded with 1.4.2.
- 41 Googlewiki JPEG/AVIF 4:4:4 controls (20 JPEG, 21 AVIF) to avoid a chroma-subsampling quality ceiling on text. All other JPEG/AVIF are 4:2:0; optimized JPEG, AVIF speed 8 one thread. Curves report the measured Pareto envelope, not a single AVIF version or extrapolated results.
- PBC4 lossless: Googlewiki 8.54 bpp, Flower 10.09 bpp, Coast 9.52 bpp. LL-only is a legal coarse prefix, not native detail. PBC3.1 retains its existing 250k working-res limit.

## Matched-rate results

| Image | Compression | Balanced | Quality | High quality |
|---|---:|---:|---:|---:|
| Googlewiki | -0.41 dB | +0.65 | +2.03 | +6.86 |
| Flower | -0.17 | +0.83 | +1.03 | +1.54 |
| Coast | -1.69 | -0.34 | +0.40 | +0.31 |

Cells are PBC4 minus PBC3.1 native RGB PSNR at real nearest-rate points. PBC4 loses all three compression anchors; SSIM1024 falls at eight of twelve anchors (Flower balanced difference negligible). Coast at 3704 vs 3771 bytes: PBC4 preserves thin structure but introduces visible sky posterization; Flower has patchier angular background/petal shapes, Googlewiki has more splotchy/ringing text at compression rate. Googlewiki improves greatly at HQ, illustrating the removed ceiling. The low-rate smooth base in 3.1 is a substantive advantage. AVIF generally retains a clear RD advantage once it operates in range. JPEG's minimum native rates on large photos leave a substantial low-rate range uncovered; no curve is extrapolated there.

Integrated piecewise log-rate ratios PBC4/PBC3.1 over each image's common metric support (not a generalization to other images): PSNR 0.949, 0.951, 1.277; SSIM1024 1.082, 1.108, 1.614 for Googlewiki/Flower/Coast. Exact intervals in rd_analysis.json. No strict JPEG RD domination established.

## Next architecture hypothesis

Investigate compact precision-preserving smooth interpolation for the initialization (separate budget from native detail), then encoder-chosen local, multiscale, rate-aware refinements with a cheap deterministic decoder: use a small procedural/transform brush dictionary, explicit positions/scales/support, entropy-coded grouped updates. Begin with oracle RD allocation, compare against this frozen transform control, only then train a probabilistic rate-aware selection policy. Reduce dense scans and fuse batched synthesis where possible. Do not equate any fixed transform with the original learned/iterative PBC concept. Evaluate native-scale artifacts with full-resolution actual decodes at all four 3.1 presets and include the low-bitrate region in future experiments.

## Reproduction

Run these scripts with the frozen PBC4 parent revision and PBC3.1 source on PYTHONPATH, and the canonical patch_policy.npz model. See metadata.json for exact dependency versions and file hashes. Run rd_sweep.py --images DIR --model MODEL --out RUN; rd_match.py with the same arguments; avif13_sweep.py --images DIR --run RUN in a separate Pillow 11.3.0 environment; merge_avif13.py --run RUN --images DIR back in the main environment; rd_chroma_control.py with the same arguments; rd_report.py --run RUN --images DIR --out VISUALS --template viewer_template.html. The scripts recreate all streams and lossless PNG comparisons. Stored CSV includes stream and decoded pixel hashes; streams and PNGs themselves are not checked into Git. Report plots use finite PSNR for lossy points and annotate the lossless endpoint.
