# Research reproduction: use the original v3.1 source modules and checkpoint.
# Add research/pbc32/round4 to PYTHONPATH after the v3.1 source directory.
# Production integration must remove the inherited temporary global hooks.
from PBC3 import PBC3
from final4 import ZeroExact

class PixelExact(ZeroExact):
    @classmethod
    def _entropy_pack(cls, body, use_lzma=True):
        return cls.ENTROPY_STORE, body

class PixelExactConservative(PixelExact):
    @classmethod
    def compress_stream(cls, image, config=None, **kwargs):
        yield from PBC3.compress_stream.__func__(cls, image, config, **kwargs)

# Dispatch legacy streams using original v3.1 codec; version 16 with PixelExact.
def decompress(data, max_patches=None):
    if isinstance(data, str):
        with open(data, "rb") as f:
            data = f.read()
    if len(data) < 6 or data[:4] != b"PBC3":
        raise ValueError("invalid PBC3 stream")
    if data[4] == 0:
        return PBC3.decompress(data, max_patches=max_patches)
    return PixelExact.decompress(data, max_patches=max_patches)
