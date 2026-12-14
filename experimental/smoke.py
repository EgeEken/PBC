import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import experimental_codecs as codecs

codec = sys.argv[1]
pulse_mode = sys.argv[2] if len(sys.argv) > 2 else None
# Use a real bundled photo, with odd dimensions to check source-size handling.
with Image.open(Path(__file__).resolve().parents[1]/"static/samples/1.jpg") as source:
    image = source.convert("RGB").resize((259, 257))
variant, q = codecs.VARIANTS[codec][len(codecs.VARIANTS[codec])//2]
data, rec, enc, dec = codecs.roundtrip(image, codec, q, require_ready=False, pulse_mode=pulse_mode)
mse = float(np.mean((np.asarray(image, dtype=np.float32)-np.asarray(rec, dtype=np.float32))**2))
assert np.isfinite(mse) and mse >= 0
root = codecs.ROOT
record = dict(ready=True, revision=codecs.REVISIONS[codec], profile=codecs.PROFILE[codec],
              smoke_variant=variant, bytes=len(data), stream_sha256=hashlib.sha256(data).hexdigest(),
              mse=mse, encode_seconds=enc, decode_seconds=dec)
if codec == "PULSE":
    record["backend"] = pulse_mode or "portable"
    if pulse_mode == "optimized":
        record["profile"] = codecs.PULSE_OPT_PROFILE
    bundle = root/"GenCodec/PULSE/checkpoints/pulse-mse"
    record["model_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir() if p.is_file()}
if codec == "JPEG_AI":
    record["model_archive_sha256"] = "3a1ce4968d2d8f13d420542d32556cd1844cdc688a7e946c6df5da77a5f1e533"
(root/("PULSE_OPT.json" if pulse_mode == "optimized" else codec+".json")).write_text(json.dumps(record))
print(json.dumps(record), flush=True)
