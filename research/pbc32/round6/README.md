# Round 6 — internal PBC3.2.2 candidates

Baseline Round 4 ZeroExact v16 research implementation, all 20 HPT images, four shipped presets and original checkpoint. All 80 baseline file sizes and MSE reproduced. Six full sweeps, 2,960 configurations, plus 64 serial-validation cases and 32 exact candidate extraction comparisons. AMD EPYC 9V74, Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1. Four concurrent single-threaded workers, warmed JIT, shuffled variant order, one encode and two decodes; serial validation three repeats. Every independent decode matched encoder reconstruction. Exclude source I/O and quality calculation. HPT is a development set, no independent holdout.

| Variant | Mean bytes | bpp | MSE | PSNR | Encode ms | Decode ms |
|---|---:|---:|---:|---:|---:|---:|
| base | 30848.525 | .202383 | 182.051 | 27.670 | 231.267 | 41.856 |
| cacheB (GlobalFast) | 21417.1625 | .157730 | 173.090 | 28.140 | 219.142 | 37.204 |
| cacheQ | 18188.85 | .134800 | 178.201 | 27.902 | 261.377 | 38.596 |
| finalMix | 19724.625 | .144444 | 175.547 | 28.065 | 257.880 | 38.539 |
| finalQ (GlobalAggressive) | 19581.05 | .145452 | 176.583 | 28.030 | 259.040 | 36.994 |

GlobalFast: -30.57% total bytes, -5.24% encoding, -11.11% decoding, +.470 dB mean PSNR, -4.92% mean MSE. 38/80 same-preset RD wins, 16 observed four-axis wins. Interpolated matched-PSNR -29.17% rate, -9.82% encode, -15.04% decode, 80.6% mean quality-span coverage. GlobalAggressive: -36.53% total bytes, +12.01% encode, -11.62% decode, +.360 dB mean PSNR, -3.00% mean MSE; matched-PSNR -35.80% rate, +8.38% encode, -11.34% decode, 84.9% coverage. 41/80 RD wins. cacheQ saves 41.04% aggregate bytes but HQ mean PSNR drops .118 dB; not preferred. Mean bpp percentage reduction differs from aggregate bytes reduction because image dimensions differ.

## Presets

GlobalFast (cap / SSE per bit): compression 125K/160, balanced 200K/80, quality 250K/45, HQ 320K/30. GlobalAggressive: 125K/160, 250K/110, 250K/38, 320K/26 plus .7 entropy-aware quantization multiplier. 32K/64K/125K/250K/500K/1M fixed caps and additional schedules tested. 64K is a faster low-rate alternative; not a universal optimum.

GlobalFast same-preset file-size reductions 18.24%, 13.46%, 29.80%, 38.32%; PSNR gains .580, .743, .430, .128 dB. Encoding changes -24.80%, -9.93%, -.35%, +11.62%; decode -25.08%, -7.60%, -12.03%, -2.67%. Both candidates improve mean MSE/PSNR for every preset, not every image.

Five >12 MP photographs (20 cases): GlobalFast -40.81% aggregate bytes, +.060 dB, -1.95% encode, -8.10% decode. GlobalAggressive -42.77%, +.016 dB, +7.48% encode, -10.24% decode.

Serial validation four images/all presets/three repetitions: base 213.232/39.285 ms encode/decode, GlobalFast 187.883/36.706, GlobalAggressive 219.712/38.305. All 64 sizes and MSE reproduced.

## Mechanism

Deterministic RD search replaces the old neural filler: coarse full-image brush and finer refinement per channel. Tile 2048 means no internal tile boundaries on HPT (very elongated images may still subdivide). Approximate conditional entropy for shortlisting, actual serialized patch bits plus clipped working SSE for selection. Sample every fourth row of large grids while using actual neighboring indices, fuse clipped SSE in Numba, cache selected serialized patch bytes and trailing accumulator bits instead of coding twice. Both cached variants reproduce all 80 uncached sizes/MSE. Aggressive variant considers entropy-aware requantization and retains it only if working RD improves. Existing stream v16 and decoder, no LZMA required.

## LZMA audit

Base: raw 2,468,231 bytes vs chosen 2,467,882, 349 bytes saved (0.01414%, 7/80). Structured 125K/250K and learned candidate 250K: zero savings in all 80 cases each. Tried presets 0, 0|EXTREME, 3, 6 with 256KiB dictionary, verified raw round trips with original decoder filters. Default LZMA cost 3.50 ms baseline, 2.37 ms structured 125K, 4.47 ms structured 250K. Disable default LZMA for global candidates, retain legacy decode. Not a universal entropy bound.

## Seams

Gradient-error MSE at known 256-pixel tile boundaries vs nearby lines, original and reconstructed RGB resampled to working size. Baseline 55.929/50.389, ratio 1.110. Blind smoothing worsens boundary error by 7.43%. Two-bit guide (64-pixel segments, radius4, 0/quarter/half/full) reduces boundary error 3.86%, +0.0617% bytes, improves 77/80 cases. Four-bit guide (32-pixel segments, radius8, selectable predicted or signed corrections) reduces 8.37%, +0.1811% bytes; stronger gradient penalty reduces 10.15%, ratio .997, essentially unchanged mean PSNR. Monkey compression boundary error 15.784 -> 7.479, nearby ~7.0. Not a perceptual guarantee. Versions 21/22 experimental; global brushes avoid internal HPT tile boundaries without format changes. Staggered pass and explicit strips not compelling.

## Reproduce

Compact candidate6.py has byte-for-byte equivalence to tested variants on four images/four presets/two candidates (32 comparisons), and uses Round 4 dependencies. From repository root set PYTHONPATH to root and research/pbc32/round4; import GlobalFast or GlobalAggressive from candidate6.py with the four shipped config presets; decode with ZeroExact. The downloadable Round 6 archive in the conversation includes full research sources, runners, all 2,960 raw measurements, serial validation, logs, LZMA audit, visual crops and analysis. Only compact candidate and findings committed here. No main or hosted changes.

Limitations: deterministic encoder, not trained policy; only compress() implemented (new streaming encoder and warmup not implemented), custom q unsupported, underlying research entropy module overrides not concurrency-safe, no hostile-stream hardening or peak memory/holdout checks. No alternative-codec benchmark or hosted timing. Do not deploy directly.
