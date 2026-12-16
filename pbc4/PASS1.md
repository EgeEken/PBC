# PBC4 pass 1 — initial representation pilot

Status: reference implementation and measurement harness, no achieved RD or speed claim until the run is completed. This is separate from previous V4-A/B streams.

- Reversible integer 5/3 lifting on native RGB/YCoCg-R, up to 6 dyadic levels by default. Coarsest approximation first; progressively add entire detail bands (not repeated whole-canvas brush renders). No resolution cap.
- Independent band packets, signed scalar quantization (scaled vs uniform across levels), density-adaptive 8/16-bit or zero-run/level storage, optional per-band DEFLATE at level 1 if it shortens the payload. This is deliberately a transparent initial entropy control, not a finished bitplane coder or learned allocator. Step 1 is lossless capacity, not a target lossless mode.
- Decoder purely algorithmic. Numba JIT CPU reference, no model. Strict packet order/size checks; legal prefix is a complete base followed by any complete packet boundary. Truncation mid-packet is rejected unless prefix mode is requested. RGB8 only; alpha, portable native library, CRC, group-local allocation and precision increments remain future work.
- Pilot JPEG/libjpeg and AVIF via Pillow (speed 8, 4:2:0, one requested thread) are reference controls, not a verified optimized dav1d build. No claim of meeting the AVIF speed gate. Source loading and metrics excluded, encode bytes-only and full RGB decode. 2 repetitions per point, primarily development data. If Git LFS assets are unavailable, explicitly labeled skimage/synthetic replacements are emitted.
- Run:
  \`python -m pip install -r pbc4/requirements-pass1.txt\`
  \`python -m unittest pbc4.test_codec -v\`
  \`python -m pbc4.benchmark --images hpt_data --out pbc4-pass1-results\`
- The output has CSV, metadata, matched-PSNR tolerance pairs / strict direct RD comparisons, failures, and \`visuals/index.html\` with full-resolution PNGs and a synchronized wipe/pan/zoom comparison. Unzip the complete artifact before opening HTML. No interpolated quality images. SSIM in viewer is native-resolution RGB for the selected comparisons. PSNR is native for all measured points.

Interpretation: first establish reversible reconstruction and two rate allocation controls. The representation still needs packet/group-level allocation, optimized entropy and memory profiling; do not infer competitive performance from losslessness. The Laplacian/DCT alternative and learned encoder remain separate later experiments.
