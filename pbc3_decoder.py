from pathlib import Path

from PBC3 import PBC3
from pbc3_types import BitReader

MAX_FILE = PBC3.MAX_FILE_BYTES


def read_file(path):
    path = Path(path)
    if path.stat().st_size > MAX_FILE:
        raise ValueError("file exceeds 64 MiB limit")
    return path.read_bytes()


def inspect(data):
    version, body = PBC3._open_body(data)
    header = PBC3._read_header(BitReader(body))
    down, original_w, original_h, width, height, color_space, channels, channel_bits, bias, alpha, count, bases, warm, warm_w, warm_h, split = header
    output_width = original_w if down else width
    output_height = original_h if down else height
    if not (width and height and width * height <= PBC3.MAX_PIXELS and channels in (3, 4) and channels == (4 if alpha else 3) and count <= 10000):
        raise ValueError("unsupported dimensions, channels or patch count")
    if not (output_width and output_height and output_width * output_height <= PBC3.MAX_PIXELS):
        raise ValueError("unsupported output dimensions")
    return dict(version=version, working_width=width, working_height=height,
                width=output_width, height=output_height, color_space=color_space,
                channels=channels, alpha=alpha, patches=count, warmup=warm,
                warmup_width=warm_w, warmup_height=warm_h, warmup_split=split,
                entropy=data[5], bytes=len(data))


def decode(data, max_patches=None):
    inspect(data)
    return PBC3.decompress(data, max_patches=max_patches).image
