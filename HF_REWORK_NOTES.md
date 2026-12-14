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

## Pass 3 — review corrections and codec timing audit
- The four bundled landing examples play in sequence before online random photos. Random photos use the prior LoremFlickr/Picsum providers, bounded downloads and timeouts, one request in flight and asynchronous prefetch up to two cycles ahead. If providers fail, are slow, or codec/benchmark resources are busy, a bundled pair is used instead. No image bytes or animation results are stored permanently. All displayed animations still use the real Quality codec.
- Fixed-height registry caption prevents hold-to-compare reflow. Opening Full comparison clears the selected codec button. RD legend toggles affect the RD scatter only; log axes are independent and ranges are recalculated from visible points. Zero values are omitted and identified on a log axis.
- The Original popup no longer uploads or encodes anything: it displays the browser's existing source file. The reconstruction endpoint also makes the variant form field optional for Original, fixing the previous HTTP 422 caused by the empty required field. For two codec results, bpp, MSE and encode/decode latency are independently colored by the better (green) and worse (red) value; ties and comparisons against Original remain neutral.
- AVIF timing audit: encode times surround one Image.save call, not queueing, matching, metric computation, PNG transport or repeated trials. The initial HF rework explicitly restricted AVIF encoding to one thread; the original mirror passed quality alone. Speed=6 is now explicit, which is Pillow's existing default. No effort/thread policy changes in this pass; prior benchmark measurements remain comparable. JPEG/WEBP/JXL use quality; JPEG2000 uses rate layers; PNG is lossless. The benchmark is not a rigorously identical thread-count comparison for every library, since other native codecs retain their defaults.
- Local isolated test (Pillow 12.3.0/libavif 1.4.2, bundled sample 4 resized to 2832x4240; not sunset or HF hardware): AVIF speed 6 q0/1 thread 1.574s; q95/1 thread 4.013s; q95/4 threads 1.361s. The thread restriction demonstrably matters. Actual sunset timing and current HF CPU quota were not independently measured. Preserve existing database and profile; use a separate run if choosing an alternative AVIF thread/effort policy.
- JavaScript syntax checked; build smoke extends original-route parameter validation and random-demo assembly with a mocked provider. Production network availability, Docker build and visual behavior remain to be verified.

## Single-thread benchmark policy (pass 3 follow-up)
- PBC, NumPy/BLAS and OpenMP retain the existing one-thread Docker settings. Native AVIF encoding remains max_threads=1, speed=6; decoding now explicitly sets Pillow AvifImagePlugin.DEFAULT_MAX_THREADS=1. JPEG XL 1.3.8 uses num_threads=0 and JpegXLImagePlugin.DECODE_THREADS=0 (zero worker threads, caller only; -1 was automatic parallelism). JPEG2000 uses OPJ_NUM_THREADS=1 for encode/decode. JPEG, WebP and PNG retain their single-threaded Pillow paths; no unsupported keyword arguments are passed. Sources checked: Pillow 12.3.0 AvifImagePlugin.py, Jpeg2KEncode.c, Jpeg2KDecode.c, _webp.c; pillow-jpegxl-plugin v1.3.8 JpegXLImagePlugin.py and Rust runner setup; OpenJPEG opj_codec_set_threads documentation.
- Shared encoding and plugin decoding controls apply to database/live benchmarks, registry matching and on-demand comparison reconstruction. Quality ladders, effort and codec source are unchanged. New database runs carry thread_policy=single-thread-v1 and explicit native settings. Prior timings may use multithreaded JXL/AVIF decoding and must not be mixed with the new profile. Existing database remains intact. Build smoke tests check policy and exercise codecs, but actual native thread usage and HF timings have not been independently profiled. This is a per-codec thread policy, not a process-wide CPU affinity restriction.

## Performance investigation and online-photo buffer
- Canonical codec, model, presets and thread settings unchanged. Dataset benchmark yields between points to pending interactive requests; removed speculative registry full-resolution decoding. Already-running native calls cannot be preempted.
- /api/performance reports queue, benchmark, random demo and cgroup CPU pressure/throttling/memory counters. Compression logs and metadata include thread CPU and wall seconds. No direct HF runtime profiling was possible in this session.
- Random photos use a two-result buffer, 60s request timeout and retry backoff. Completed results survive carousel rotation; provider failures are logged. Bundled assets remain the fallback while resources are busy or providers unavailable. No claim that third-party providers are reachable on HF until deployment.
