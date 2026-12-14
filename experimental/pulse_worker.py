import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
import torch
from codec.checkpoint import load_model
from codec.images import read_image, save_image
from codec.runtime import compress_image, configure_runtime, decompress_image

bundle, source, bit, output, qp, timing = sys.argv[1:]
torch.set_num_interop_threads(1)
configure_runtime("cpu", 1)
model = load_model(bundle, "cpu")
warm = torch.zeros((1, 3, 64, 64), device="cpu")
warm_data, _ = compress_image(model, warm, int(qp))
decompress_image(model, warm_data)
image = read_image(Path(source), "cpu")
data, enc_ms = compress_image(model, image, int(qp))
Path(bit).write_bytes(data)
reconstruction, dec_ms = decompress_image(model, Path(bit).read_bytes())
save_image(reconstruction, Path(output))
Path(timing).write_text(json.dumps({"encode_seconds": enc_ms/1000, "decode_seconds": dec_ms/1000}))
