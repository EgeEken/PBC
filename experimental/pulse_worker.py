import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path.cwd()))
import torch
from codec.checkpoint import load_model
from codec.images import read_image, save_image
from codec.runtime import compress_image, configure_runtime, decompress_image

bundle, source, bit, output, qp, timing, backend, mode = sys.argv[1:]
qp = int(qp)
torch.set_num_interop_threads(1)
configure_runtime("cpu", 1)
if mode != "decode":
    image = read_image(Path(source), "cpu")
enc = dec = None

if backend == "optimized":
    from codec import bitstream
    from deployment.cpu_amd_epyc_9v84_single_thread.runtime import Codec

    # Per-request IR directory: no unbounded cache of visitors' shapes/QPs.
    export_dir = Path(bit).parent / "ir"
    if mode != "decode":
        height, width = image.shape[-2:]
        encoder = Codec(bundle, height=height, width=width, qp=qp, export_dir=export_dir)
        encoder.set_image(image)
        encoder.compress()
        start = time.perf_counter()
        data = encoder.compress()
        enc = time.perf_counter() - start
        Path(bit).write_bytes(data)
        del encoder, image, data
        gc.collect()
    if mode != "encode":
        data = Path(bit).read_bytes()
        metadata, _ = bitstream.unpack(data)
        decoder = Codec(bundle, height=metadata["height"], width=metadata["width"], qp=metadata["qp"],
                        stream_metadata=metadata, export_dir=export_dir)
        decoder.decompress(data)
        start = time.perf_counter()
        reconstruction = decoder.decompress(data)
        dec = time.perf_counter() - start
else:
    model = load_model(bundle, "cpu")
    warm = torch.zeros((1, 3, 64, 64), device="cpu")
    warm_data, _ = compress_image(model, warm, qp)
    if mode != "encode":
        decompress_image(model, warm_data)
    if mode != "decode":
        data, enc_ms = compress_image(model, image, qp)
        Path(bit).write_bytes(data)
        enc = enc_ms / 1000
    if mode != "encode":
        reconstruction, dec_ms = decompress_image(model, Path(bit).read_bytes())
        dec = dec_ms / 1000

if mode != "encode":
    save_image(reconstruction, Path(output))
Path(timing).write_text(json.dumps({"encode_seconds": enc, "decode_seconds": dec, "backend": backend}))
