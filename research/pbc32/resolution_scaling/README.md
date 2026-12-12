# PBC3.2 resolution scaling pilot

Date: 2026-12-12. Candidate: Round 4 ZeroExact; baseline vectorized PBC3.1.2. This is a separate exploratory benchmark, not a change to the codec or deployed Space.

## Objective

Eventually produce a fixed-axis RD animation of the same ten genuine >=50 MP natural photographs at 50, 24, 12, 8, 4 and 1 MP. Include native JPEG, WebP, JPEG XL and AVIF and separate resize-enabled comparisons. Never enlarge an original to simulate a high-resolution photograph; freeze the image manifest before seeing codec outcomes. Include absolute file size and CPU latency alongside bpp. No GIF produced yet.

## Pilot execution

External downloads and current HF benchmark source were unavailable to the execution environment. Used the five attached HPT photographs at >=12 MP (coast, ducklings, field, flowers, sunset; each 12,007,680 pixels), generating each 1/4/8/12 MP reference directly from the original with Lanczos, EXIF orientation normalization and ICC-to-sRGB conversion if applicable. These are development-set JPEGs, not an independent holdout.

1120 unique configurations: 5 photos x 4 resolutions x 56 points, comprising 8 PBC points and 48 alternative points per photo-resolution. Original learned checkpoint, four shipped presets and 250K default working canvas. All 80 PBC pairs independently decoded and matched encoder output and each other pixel-for-pixel. RGB MSE and PSNR on full reference-sized reconstructions, actual bytes x8/reference pixels. Alternative codec controls at native resolution, 250K and 1M caps (Lanczos downsample + bicubic reconstruction; 8 bytes framing original dimensions; include resizes in timing). JPEG quality 1/5/20/50, 4:2:0 optimize=True; WebP quality 0/5/20/50, method 4; AVIF quality 0/5/20/50, speed 6, 4:2:0, max_threads=1; FFmpeg libjxl distance 15/10/5/2, effort 3, threads=1. These settings are independent, not confirmed to match the Space. One timing trial per case, three concurrent workers on EPYC 9V74, warmed JIT/model, exclude source IO and metrics; JXL includes process launch and pipes. Exploratory timings only. First output snapshot was corrupted, discarded and rerun in /tmp; completed rerun contains all cases and no missing/duplicate rows.

## Results

| MP | PBC3.2 bpp (mean all presets) | PSNR dB (equal to 3.1.2) | Size reduction | Encode reduction | Decode reduction |
|---:|---:|---:|---:|---:|---:|
| 1 | .2079 | 29.299 | 27.40% | 42.82% | 14.17% |
| 4 | .0558 | 28.194 | 27.12% | 38.47% | 33.16% |
| 8 | .0267 | 27.918 | 27.33% | 36.69% | 41.31% |
| 12 | .0182 | 27.718 | 27.56% | 31.02% | 42.80% |

| MP | PBC3.2 minimum measured bpp | JPEG | WebP | JXL | AVIF |
|---:|---:|---:|---:|---:|---:|
| 1 | .05154 | .06874 | .07139 | .12619 | .04760 |
| 4 | .01336 | .06244 | .05994 | .10197 | .03536 |
| 8 | .00686 | .06047 | .05575 | .09194 | .03030 |
| 12 | .00407 | .05940 | .05363 | .08639 | .02776 |

Native AVIF reaches higher PSNR at its lowest tested rate. No native AVIF/PBC per-image PSNR overlap at 8 or 12 MP; no extrapolation and no established equal-quality AVIF win.

At 12 MP PBC Compression: mean 6116.4 bytes, 25.853 dB, 281.93 ms encode, 61.78 ms decode. Native AVIF q0: 41671.2 bytes, 31.856 dB. 250K AVIF q5 + upscale: 2346.2 bytes, 25.877 dB, 185.71 ms encode, 100.16 ms decode. These are means of settings, not individually matched PSNR. On common per-image PSNR support, geometric mean PBC/AVIF bpp ratio against the envelope of measured native/250K/1M AVIF points: 2.714x, 2.747x, 2.687x, 2.787x at 1/4/8/12 MP respectively, 18/20 PBC configurations overlapping at each scale. PBC's fixed working resolution is a real integrated low-bitrate operating mode, but ordinary codecs with an external resize can exploit the same effect. It would be misleading to claim that native-codec bitrate floors prove superior rate-distortion.

## Follow-up and audit

Repeat on 10 independent genuine >=50 MP images; freeze dimensions, hashes, source licenses. Use direct codec bindings, serial repeated timing, widened quality/effort ladder and 62.5K/125K/250K/500K/1M controls. Keep native and resize-enabled envelopes separate. Plot fixed log-bpp and fixed PSNR axes, include sample counts, no extrapolation, no cherry-picking. PSNR measured against a different reference at each scale, not directly equivalent distortion across scales. Add MS-SSIM or a perceptual metric, peak memory, bootstrap by image. Source candidates: Wikimedia Commons Category:Large_images and 50+ MP camera categories, DIV8K (filter actual image dimensions).

Current hosted benchmark source was inaccessible. Audit exact deployed source before certifying: dimensions and byte counts, RGB arithmetic, reference at full original resolution, actual independent decode, consistent image subset and preprocessing, settings/efforts/threads, total resize timing, warmup/repetitions, cached DB keys including source hashes/codecs/versions/settings/hardware. Chart direction upper-left is best. A hosted cross-codec issue would not by itself invalidate the independently verified PBC-to-PBC results.

The full downloadable pilot archive in the conversation includes scripts, raw 1120-point CSV, manifest, per-step logs, aggregate curves, matched-point summaries, static fixed-axis plot and exact Round 4 implementation. This commit preserves the research findings and future animation plan; it does not deploy anything.
