# PBC 3.1 HF rework — first review pass

Base: exact mirror f19ded8a70adb3f365396f0aee8fd3ef2f8a4a82 of HF a2e4b17cc627c9826242651363204b7cc9ffabfa.

## Codec provenance
Public name: PBC 3.1. Internal revision: pbc31.3-pixel-exact-v16. The following Git blobs match the supplied PBC3_1_3_Source.zip source byte-for-byte, verified against Git blob hashes calculated independently from the uploaded archive.

- PBC3.py: 99536d0b4015aaf64e7a7dbd495200be1d962fe8
- learned_filler.py: fbc4e09efb6c794f0c7337a63a2f7cc9567c2cab
- pbc3_entropy.py: d385f916169e0ead66d528161d2e8d31d3fc1d5e
- pbc3_exact_search.py: 279e59a5f2ecd823bec35734ec12600c8b4a8388
- pbc3_features.py: 04a4d9ee5813dac786f847a7ee8c486e42dcb9a4
- pbc3_heads.py: 1ced270d39c7bca63011e5c5ddf3f606b71fb489
- pbc3_ops.py: c5e7bad1456b5acfef390a6e0aebc276c4c049e6
- pbc3_resize.py: ca730f198663b2dd98bfd01786b8835555fd3271
- pbc3_types.py: ac5ce5603715cce84ebca5606a30c693ec25645b
- pbc3_decoder.py: 950885b7da95d2ba183cdecbaa11708562e45322

The original model LFS pointer is unchanged: SHA-256 ffaf24aa5447b3602c53a5c4c8df14a68ee16e6bded39331d973f38d0f1ea62f. Encoder writes v16; decoder accepts v0 and v16. The released source's 32 MP and 64 MiB decoder limits are preserved. No new lossy algorithm or model. The web wrapper disables internal MSE calculation for timing and computes source-resolution RGB MSE separately. Alpha is retained in user-facing reconstruction but excluded from RGB metric comparisons.

## UI and runtime
- Original dark/red landing-page and codec workflow retained. The roster replays the actual High Quality bitstream in patch order using a square 384 px crop of each bundled sample; four seconds of ordered frames plus a one-second final hold. Lossless animated WebP, source crop and final frame are generated once during the Docker build and served directly; development fallback generates and caches per sample per process. No synthetic painting or external random photo requests.
- Four preset buttons, Auto / Semi-Auto / Manual controls. Removed obsolete config fields that do not exist in the released codec.
- Registry comparison captions include byte ratio, RGB MSE ratio, encode and decode latency ratios. Comparison matches actual PBC bytes per pixel, returns binary full-resolution PNG, and reports nearest measured bitrate. Full comparison appears once two or more alternative codecs have been generated, in PBC/JPEG/JPEG2000/WebP/JXL/AVIF order. Quality toggle MSE/PSNR.
- Database and Live benchmark tabs. Database opens by default; existing runs remain selectable, multi-codec complete run preferred. Dataset benchmark run appends rows; public start/stop remain. Live benchmark evaluates one uploaded image and streams measured points without persisting the upload or results to the shared database. Dataset thumbnail gallery.
- No training or Optuna routes or UI; obsolete research code removed from this deployment branch but retained in its original mirror commit and research branches. Public destructive DB upload/reset endpoints removed; download remains (when not writing). No runtime database files committed.
- Shared serial measurement lock limits contention across interactive codec operations and benchmark points. DB and live benchmark jobs are mutually exclusive. Cancelled compression discards its result; the exact canonical encoder does not expose mid-call cancellation. Existing v0/v16 decoder and animation export retained.

## Benchmark interpretation
New database runs record source/model/input hashes, preset values, dependency versions, randomized job order and timing scope. Per-image trial medians are averaged over images for plotted operating points. A PBC encode includes its required reconstructed preview, but excludes final MSE; native alternative encodes measure file generation, with independent decode timed separately. AVIF max_threads=1; other native encoder settings use Pillow/plugin defaults except quality/rate. Historical data is not re-labelled as the new codec. Incomplete historical coverage is explicitly flagged. Speed bars are descriptive averages over displayed settings, not matched-quality claims. MSE/PSNR at native reference size; no forced upsampling to hide dimension errors. PSNR 99 dB is a display sentinel for exact RGB reconstruction.

## Deployment
Apply only the diff from the mirror to the selected review commit; preserve both runtime databases and all HF secrets. Confirm /api/health reports version 3.1 and stream_version 16. Verify real samples/model are materialized (not LFS pointers). No release, main branch or research branch changes. Exact source was checked against the uploaded ZIP; browser rendering, actual HF timings and the historical live database are subject to deployment review.

## Build validation
The Docker environment pins Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0, Numba 0.65.1 and llvmlite 0.47.0 to match the supplied local codec benchmark environment; native JPEG XL plugin pinned to 1.3.8. The image build generates the four demo assets from the exact codec and runs `tests/smoke_hf.py` covering all four PBC presets, independent decode, multipart comparison, all seven benchmark codecs and demo durations/final pixels. No production database is read or changed by the smoke test. The local synthetic/sample replay test passed using the extracted canonical source; the complete Docker build and visual review have not been executed in this session.

## Pass 2 — review corrections
- Landing uses Quality preset and subtle 1 px red brush-region outlines on replay frames (not on the held final reconstruction). Four seconds plus a one-second final hold. Actual codec source is unchanged.
- Database pause/resume uses a thread event between measurements. Active elapsed time excludes pauses, and estimated total time is extrapolated from completed measurements. Pause is process-local; a Space restart stops the run, retaining committed rows.
- Live benchmarking uses browser-orchestrated sequential requests to the HF CPU, one upload per active session (raw source retained temporarily with a token), selectable 1/2/3/5 trials, pause at measurement boundaries, stop/abort, progress and ETA. It retains partial measurements in memory while the page remains open; a page reload loses the live run. Expired source tokens are refreshed automatically. No benchmark reconstructions are cached on the server. Individual measured codec points open a two-sided on-demand reconstruction viewer with synchronized pan/zoom, independent codec and quality selectors, and abortable requests.
- Dataset cards load the original image, not its thumbnail, and the most recent complete database run's corresponding measurements if available. Re-run remains available.
- Registry matching is serialized in the browser; backend capacity waits rather than rejects ordinary bursts. The viewer prefetches full-size PBC reconstruction, reserves fixed image geometry, and displays decoded images only after they are ready. Dashboard adds the RD scatter, removes PSNR toggle/subtitle, and supports one active ascending sort across all four bar charts. No codec timings or fidelity changed.
- Deployment must archive the old benchmark DB outside the Space repository and replace it with a fresh empty results DB, as explicitly requested. Do not remove the unrelated sweep DB. No DB reset endpoint is exposed publicly.
- JavaScript syntax checked before commit. Added build smoke checks for point evaluation and on-demand comparison reconstruction; full runtime/browser/production test pending deployment.
