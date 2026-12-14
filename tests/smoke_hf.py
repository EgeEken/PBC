import io
import json
import sys
import threading
import time
from email import policy
from email.parser import BytesParser
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server
import pbc3_benchmark as benchmark
from PBC3 import PBC3


def multipart(response):
    assert response.status_code == 200, response.body[:500]
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + response.headers["content-type"].encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + response.body
    )
    return {part.get_param("name", header="Content-Disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()}


def main():
    event = threading.Event()
    arr = np.random.default_rng(2003).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    image = Image.fromarray(arr)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    source = buf.getvalue()
    for preset in ("compression", "balanced", "quality", "high_quality"):
        result = multipart(server._compress(event, {"mode": "Auto", "auto_config": preset, "delivery": "preview"}, source, time.perf_counter()))
        meta, stream = json.loads(result["metadata"]), result["pbc"]
        assert stream[:5] == b"PBC3\x10"
        assert meta["compressed_bytes"] == len(stream)
        assert meta["width"] == image.width and meta["height"] == image.height
        assert meta["bpp"] == len(stream) * 8 / (image.width * image.height)
        decoded = server._decode(event, stream, "png")
        assert decoded.status_code == 200
        decoded_pixels = np.asarray(Image.open(io.BytesIO(decoded.body)).convert("RGB"))
        assert np.array_equal(decoded_pixels, np.asarray(PBC3.decompress(stream).image))
        assert np.array_equal(decoded_pixels, np.asarray(Image.open(io.BytesIO(result["preview"])).convert("RGB")))
    comparison = multipart(server._compare(event, source, stream, "JPEG", meta["bpp"]))
    stats = json.loads(comparison["metadata"])
    assert stats["compressed_bytes"] == len(comparison["pbc"])
    assert stats["encode_seconds"] > 0 and stats["decode_seconds"] > 0 and stats["pbc_decode_seconds"] > 0
    assert Image.open(io.BytesIO(comparison["preview"])).size == image.size
    for codec, variant, q in (("PBC3", "quality", None), ("JPEG", "q1", 1), ("JPEG2000", "q0", 0),
                              ("WEBP", "q0", 0), ("JXL", "q0", 0), ("AVIF", "q0", 0), ("PNG", "lossless", 0)):
        row = benchmark.evaluate(arr, codec, variant, q)
        assert row["bpp"] > 0 and row["encode_seconds"] > 0 and row["decode_seconds"] > 0, row
        assert row["mse"] >= 0
    point = server._benchmark_point(event, source, "JPEG", "q30")
    assert point["q"] == 30 and point["bpp"] > 0
    compared = multipart(server._benchmark_reconstruct(event, source, "JPEG", "q30"))
    point_meta = json.loads(compared["metadata"])
    assert point_meta["bpp"] == point["bpp"]
    assert abs(point_meta["mse"] - point["mse"]) < 1e-8
    original = multipart(server._benchmark_reconstruct(event, source, "Original", ""))
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(original["preview"])).convert("RGB")), arr)

    for sample in (1, 2, 3, 4):
        animation, final, _ = server.demo_frames(sample)
        with Image.open(io.BytesIO(animation)) as im:
            durations = []
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
                durations.append(im.info.get("duration", 0))
            assert sum(durations) == 5000, (sample, durations)
            assert durations[-1] >= 1000, (sample, durations)
            assert np.array_equal(np.asarray(im.convert("RGB")), np.asarray(Image.open(io.BytesIO(final)).convert("RGB")))
    print("HF smoke: four v16 presets, independent decode, JPEG match, all benchmark codecs and four real demo animations passed")


if __name__ == "__main__":
    main()
