# Experimental benchmarks (PBC4-A)

This is the deployment-side research adapter, not a change to the stable PBC3 codec or production benchmark database. The native canvas brush implementations and trained tiny model coefficients originate from PBC4 research branch commit `694347a4cd956f098a37295280b0caaac77b65fb`. The current fixed candidate is PBC4A (learned initialization budget). All nine fixed policies are selectable in Benchmarks → Experimental; no per-point oracle selects a winner.

The archived snapshot contains 439 measured operating points on five development images. These are historical measurements (including differing timing passes), not new HF CPU timings. For archive comparisons the original image hash is checked and the native PNG is regenerated on demand: only a decoded RGB hash matching the historical measurement is accepted. A different codec/library build may fail to reproduce some points; run a fresh benchmark in that case. No historical DB rows are added or changed. Fresh rows can be exported as JSON.

Fresh runs reuse Live's randomized serial trial workflow. PBC4 targets are the actual PBC3.1 compression, balanced, quality and HQ stream sizes for that input; optional 2× and 4× HQ targets examine the ceiling. Do not schedule PBC4 below compression. Conventional rate sweeps can bracket those points. Actual stream bytes, native PSNR/MSE, encode and decode latency are reported; warmup, metrics, transport and PBC3 target discovery are excluded from measured PBC4 timings. Speed bars are descriptive means, not matched-quality rankings. The same quality-vs-time plots and native synchronized viewer are available.

## Research acceptance

- 4.x must eventually strictly RD-dominate PBC3.1 across the meaningful compression-to-HQ overlap, per image and resolution group, rather than just improving an average or higher-quality ceiling. Ideally also improve matched-quality encode and decode latency versus 3.1. The existing AVIF decode-speed and learned-codec speed gates remain.
- Native-resolution coarse initialization and learned brush allocation with an algorithmic decoder remain the architectural rules. Preserve real detail and natural blur; reject offensive visual artifacts regardless of numeric gains.
- The current experiments have not established those wins. Future experiments should publish fixed policies and their raw measurements to this tab, with timing provenance, exact source and stream/pixel hashes, images for visual evaluation, and matched-rate/matched-quality comparisons. Keep previous policies available for comparison. No need for standalone HTML reports.
- Register additional variants in `registry.py` and update `archive.json` using verified research artifacts. The UI discovers registered policies via the catalog endpoint. The archive export script accepts the original research workspace as its argument.

Test: `python -m unittest discover -s tests -p test_research_benchmark.py`. The archive test verifies representative historical reconstruction hashes; an exact archive mismatch should be investigated rather than silently presenting different pixels.
