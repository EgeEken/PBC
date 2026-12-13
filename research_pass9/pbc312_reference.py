"""Grid writer from Space revision 8cd36971c869b6b9ee3254ae982f446a804e5f6f."""

import operator

import numpy as np


def write_grid(bw, values, bitcount):
    bitcount = operator.index(bitcount)
    if not 0 <= bitcount <= 16:
        raise ValueError('grid bit width must be in 0..16')
    if not bitcount:
        return
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in 'iub':
        raise ValueError('grid values must be a flat integer array')
    values = values.astype(np.uint16, copy=False)
    shifts = np.arange(bitcount - 1, -1, -1, dtype=np.uint16)
    bits = ((values[:, None] >> shifts) & 1).astype(np.uint8).ravel()
    if bw.nbits:
        prefix = ((bw.acc >> np.arange(bw.nbits - 1, -1, -1)) & 1).astype(np.uint8)
        bits = np.concatenate((prefix, bits))
    whole = len(bits) // 8 * 8
    bw.data.extend(np.packbits(bits[:whole]).tobytes())
    bw.nbits = len(bits) - whole
    bw.acc = 0
    for bit in bits[whole:]:
        bw.acc = (bw.acc << 1) | int(bit)
