"""Grid changes from GitHub revision 8245f239f22fa0bcbadb884557ee373b85fdfb78."""

import numpy as np

from PBC3 import PBC3
from pbc3_types import BitReader, BitWriter


class PBC312(PBC3):
    @classmethod
    def _write_grid(cls, bw: BitWriter, flat, bitcount: int) -> None:
        """## Writes a flat grid of palette indices using vectorized bit packing"""
        vals = np.ascontiguousarray(flat, dtype=">u2")
        bits = np.unpackbits(vals.view(np.uint8)).reshape(-1, 16)[:, 16-bitcount:].ravel()
        if bw.nbits:
            prefix = (bw.acc >> np.arange(bw.nbits-1, -1, -1)) & 1
            bits = np.concatenate((prefix.astype(np.uint8), bits))
        full = bits.size // 8 * 8
        bw.data.extend(np.packbits(bits[:full]).tobytes())
        bw.nbits = bits.size - full
        bw.acc = int(np.packbits(bits[full:])[0]) >> (8-bw.nbits) if bw.nbits else 0

    @classmethod
    def _read_grid(cls, br: BitReader, n: int, bitcount: int) -> np.ndarray:
        """## Reads a flat grid of palette indices using vectorized bit unpacking"""
        needed = n * bitcount
        count = max(0, (needed - br.nbits + 7) // 8)
        raw = br.data[br.i:br.i+count]
        if len(raw) != count:
            raise EOFError("bitstream ended early")
        br.i += count
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
        if br.nbits:
            prefix = (br.acc >> np.arange(br.nbits-1, -1, -1)) & 1
            bits = np.concatenate((prefix.astype(np.uint8), bits))
        br.nbits = bits.size - needed
        br.acc = int(np.packbits(bits[needed:])[0]) >> (8-br.nbits) if br.nbits else 0
        return bits[:needed].reshape(n, bitcount) @ (1 << np.arange(bitcount-1, -1, -1, dtype=np.uint16))
