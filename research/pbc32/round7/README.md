# Round 7 — internal PBC3.2.3

Baseline: Round 6 GlobalFast (blob 14a5b87dee8f6d3501178a084067863a376276b6), deterministic encoder, v16. Not the live Space. All 80 baseline size/MSE pairs reproduced. 20 HPT images, four presets, warmed AMD EPYC 9V74, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1. 3072 PBC configurations (2000 full-sweep, 976 four-image screening, 96 serial), plus 230 cross-codec configurations. All independent v16 decodes matched encoder reconstruction. Four concurrent single-threaded workers for full sweeps; final sweep two repetitions, serial six-image validation three repetitions. Randomized variant order; include full-size encoder preview, exclude image IO, quality computation and verification. HPT is development data, not a held-out test.

| Variant | Mean bytes | PSNR | MSE | Encode ms | Decode ms | Matched-rate change | Matched-encode change | Matched-decode change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 21417.16 | 28.140 | 173.090 | 219.976 | 40.168 | 0% | 0% | 0% |
| proxy (FastProxy) | 21952.10 | 28.210 | 171.849 | 116.339 | 38.145 | -0.82% | -45.93% | -2.73% |
| proxyq (FastProxyQuant) | 18274.73 | 27.913 | 178.934 | 140.437 | 38.065 | -9.31% | -32.27% | +0.28% |
| proxyadapt | 17538.11 | 27.852 | 180.048 | 162.305 | 38.791 | -10.43% | -21.68% | +2.03% |
| proxylocalq | 15750.93 | 27.542 | 188.662 | 158.809 | 36.910 | -10.28% | -18.15% | +1.35% |
| proxythird | 14967.23 | 27.468 | 192.387 | 182.308 | 37.775 | -11.60% | -6.81% | +4.39% |

Matched values integrate log ratios over per-image overlapping PSNR frontiers, not exact equality trials. Mean overlap for proxy 94.5%, proxyq 92.3%, proxyadapt 90.3%, proxylocalq 87.6%, proxythird 88.9%. Proxy same-preset size +2.50%, mean PSNR +.070dB, 80/80 faster encode, only 8/80 byte/pixel identical, per-case PSNR change -1.15 to +2.27dB. Pure exact code optimization maintained all 80 streams, matched encode -5.54%. Preparation-only -27.85% matched encode, +1.64% matched rate.

Cap sweep separate baseline 205.376/39.587ms: highcap (FastProxyHigh) 20454.80 bytes, PSNR 28.036, MSE 164.274, encode 183.693ms, decode 44.262ms; matched-rate -14.01%, encode -11.34%, decode +6.52%, overlap 91.9%. Higher cap 250/400/500/640K: matched rate -16.36%, encode +6.79%, decode +16.42%, overlap 87.5%. No 30% equal-quality further win.

Serial six-image x four-presets x three-repeats: baseline 185.249/33.344ms; proxy 93.120/33.123ms (-49.73%/-0.66%), bytes 20115.58 -> 20107.96 and PSNR 29.115 -> 29.154. Proxyq 121.295/33.275ms; highcap 162.327/39.146ms. All 96 serial sizes/MSE reproduced earlier sweeps. No statistical significance claim.

## Mechanism

Warmed field.jpg Quality profile: preparation ~46%, brush search ~36%, output resize ~16%. Resize RGB first with Pillow reducing_gap=2 then convert small image to YCbCr. Skip unnecessary full-resolution copies; fallback for alpha/non-RGB. This changes targets slightly, not exact. Estimate candidate continuous distortion as max(0,current clipped SSE - (pixels/cells)*sum(cell_residual^2)) instead of rendering every candidate grid, add scaled grid quantization SSE and entropy proxy. Not a rigorous bicubic bound. Render and serialize finalists before accepting. Fused Numba quantization computes indices, quantized grid and squared error together. No new C/Rust dependency; kernels already native. Preserve 125/200/250/320K schedule for proxy/proxyq, no LZMA. Quant uses existing static entropy-aware quantization; adaptive variant tracks actual range-coder probabilities. Joint pruning changed no files on 16 cases; refitting expensive and modest. No new learned policy trained.

Retrospective oracle across 2000 full-sweep rows (including alternative preset labels) picks smallest same-image file with MSE <= original. 1,713,373 -> 1,415,226 bytes (-17.40%), 64/80 strictly smaller, mean PSNR +.166dB. Not a practical encoder or theoretical bound.

## AVIF pilot

Five 12.00768MP HPT photos, four PBC variants x four presets and AVIF 64/125/250/500/1000K caps, q0/5/10/20/35/50, speed6, 4:2:0, single thread. Two serial repetitions, 230 configurations. AVIF uses RGB reducing_gap=2 downsampling and same exact bicubic upsampler, includes 8-byte dimension overhead. PBC encode includes returned preview, AVIF encode only produces file. Geometric mean PBC/AVIF ratios interpolated at same per-image PSNR on AVIF RD envelope, 20/20 PBC points each: base rate 1.889, encode 1.540, decode 1.062; proxy 1.895/.673/1.041; proxyq 1.724/.817/1.026; highcap 1.668/.933/1.175. AVIF still substantially better in bitrate. Limited setting-specific comparison; not complete RD-complexity frontier.

## Implementation and reproduction

candidate7.py (blob 34fd83f5c2eab8e9628633bb5c4b1d7c2b92b3a6) defines FastProxy, FastProxyQuant and FastProxyHigh. Add root, round4 and round6 paths to PYTHONPATH. Uses existing v16 ZeroExact decoder. Compact implementation verified byte-for-byte against measured variants on five images, four presets, three variants (60 comparisons), all decoded independently. Full research archive PBC32_round7.zip in conversation contains all source, benchmark runner, raw trials, analysis, logs and reproduction instructions; only compact candidate and findings committed here. HPT holdout and visual artifact evaluation, peak memory, custom configs, streaming/warmup, inherited global override concurrency and parser hardening remain outstanding. Do not deploy directly. Main and HF unchanged.
