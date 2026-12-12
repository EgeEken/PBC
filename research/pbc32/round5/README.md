# Round 5 — PBC3.2.2 research

Baseline: Round 4 ZeroExact, stream version 16, original learned checkpoint and four shipped presets. All 80 original HPT byte/MSE pairs reproduced, including both alpha images. No deployment changes. Research code only. Full sweeps used concurrent single-threaded workers and warmed code. Serial validation used four images, four presets, four variants and three randomized repetitions. HPT is a development set, not a held-out test. Timings are local to each sweep.

## Results

Matched-PSNR rate changes (interpolation over common per-image quality intervals):
- Reconstruction-aware downsampling +11.17%.
- Actual entropy-cost action reranking -0.46%.
- Distilled action head +0.14%.
- Strong joint brush refitting -17.18%.
- Improved initialization + existing learned residuals -16.16%.
- Full-image brushes alone -14.04%.
- Exhaustive coarse-to-fine -30.71%.
- Accelerated coarse-to-fine -27.25%.
- Learned coarse-to-fine -13.95%.

proxy256: mean bytes 25.38 KB vs 30.85 KB, PSNR 28.419 vs 27.670, encode 342.18 vs 332.26 ms, decode 56.97 vs 57.44 ms. Matched-rate -26.98%, matched encode -0.38%, decode -3.67%, mean quality-span overlap 47.4%. Deterministic encoder, unchanged decoder.

learnproxy_short3 (candidate5.py): original checkpoint, 20% original patch budget, 3x original rate multiplier for initialization. Mean bytes 26093.9625 vs 30848.525, bpp .17798193 vs .20238251, PSNR 27.9322 vs 27.6698, MSE 182.30875 vs 182.05105, encode 219.263 vs 221.123 ms, decode 36.455 vs 41.068 ms. Integrated matched-rate -17.90%, encode +2.38%, decode -12.50%, mean overlap 85.7%. Not strictly better on every image. Extracted candidate verified byte-equivalent to the tested variant on coast.jpg and monkey.png across four presets (eight comparisons). Use round4 source on Python path and original checkpoint. From the round4 source directory, with round5 on Python path, import LearnedProxyShort3 from candidate5; compress using a shipped PBC3Config preset and decode with ZeroExact. The temporary override is not thread-safe.

wide125: deterministic 125K cap, more palette options, matched rate -17.43%, encode -17.19%, decode -25.76%, 61.9% quality-span overlap on 19 images. Mean PSNR falls .244 dB at original preset labels. Compression preset alone: -13.73% bytes, +.57 dB, -31.46% encode and -29.10% decode.

Stateful cross-patch entropy coding saves only ~1-2% extra aggregate bytes with exact pixels and requires stream versions 18-20; not recommended yet.

Actual-cost teacher distillation: 1702 samples on 14 scikit-image training images, 369 samples on three validation images; validation action agreement 56.91% -> 62.33%; no HPT rate improvement.

## Representation diagnostic

2514 candidate rows (including baseline and other preset settings), choose smallest actual version-16 file with MSE <= reference preset for the same image. All 80 cases nonworse, 78 strictly smaller, two original files retained. Aggregate 2467882 -> 1673600 bytes (-32.1848%), paired mean reduction 26.74%, mean PSNR +.260 dB, mean MSE 172.123 vs 182.051.

| Preset | Original bytes | Selected bytes | Strict wins |
|---|---:|---:|---:|
| Compression | 177283 | 150525 | 18/20 |
| Balanced | 382614 | 294915 | 20/20 |
| Quality | 709439 | 513569 | 20/20 |
| High quality | 1198546 | 714591 | 20/20 |

Excludes incompatible carry variants and later learned-proxy sweep. Retrospective multi-encode search, not a usable single-pass encoder or mathematical optimality bound; selected individual encoding times do not account for search.

## Serial validation

All 64 file sizes/MSE reproduced. Mean median encoding/decoding ms: base 214.135/38.601; proxy256 221.720/37.538; wide125 189.948/27.598; learnproxy_short3 223.656/35.006. No timing significance test.

## Next steps

Train an initialization/partitioning policy against the structured search teacher rather than fine-tuning the old brush action head alone. Calibrate presets on separate data and validate on an independent test set. Preserve version 16. Prototype monkeypatches are not thread-safe; structured encoder warmup unsupported; only shipped presets tested. Patch rate objective excludes outer LZMA interaction; final metrics use actual complete streams and decoded original-resolution outputs. No new AVIF comparison, no memory benchmark, no hosted-port timing. Full experiment source, checkpoints, runners and raw CSVs are in the Round 5 downloadable research archive; this branch includes the compact learned candidate and findings, not the complete archive.
