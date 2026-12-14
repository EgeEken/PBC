"""Instrument the reference coder stream operations, excluding model loading and PNG output."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path.cwd()))
import torch

mode, timing, *args = sys.argv[1:]
sys.argv = [sys.argv[0], *args]
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
if mode == "encode":
    from src.reco.coders.encoder import RecoEncoder, RecoEncoderProcess
    cls, attr, process = RecoEncoder, "encode_stream", RecoEncoderProcess
else:
    from src.reco.coders.decoder import RecoDecoder, RecoDecoderProcess
    cls, attr, process = RecoDecoder, "decode_stream", RecoDecoderProcess

original = getattr(cls, attr)

def measured(self, *a, **kw):
    if self.ce.target_device != "cpu":
        raise RuntimeError("JPEG AI did not select CPU mode")
    start = time.perf_counter()
    result = original(self, *a, **kw)
    Path(timing).write_text(json.dumps(time.perf_counter() - start))
    return result

setattr(cls, attr, measured)
process(None).process(None)
