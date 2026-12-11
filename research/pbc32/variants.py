import numpy as np
from PBC3 import PBC3

class VectorPBC3(PBC3):
    @classmethod
    def _write_grid(cls, bw, flat, bitcount):
        vals = np.ascontiguousarray(flat, dtype='>u2')
        bits = np.unpackbits(vals.view(np.uint8)).reshape(-1, 16)[:, 16-bitcount:].ravel()
        if bw.nbits:
            prefix = (bw.acc >> np.arange(bw.nbits-1, -1, -1)) & 1
            bits = np.concatenate((prefix.astype(np.uint8), bits))
        full = bits.size // 8 * 8
        bw.data.extend(np.packbits(bits[:full]).tobytes())
        bw.nbits = bits.size - full
        bw.acc = int(np.packbits(bits[full:])[0]) >> (8-bw.nbits) if bw.nbits else 0

    @classmethod
    def _read_grid(cls, br, n, bitcount):
        needed = n*bitcount
        count = max(0, (needed-br.nbits+7)//8)
        raw = br.data[br.i:br.i+count]
        if len(raw) != count:
            raise EOFError('bitstream ended early')
        br.i += count
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
        if br.nbits:
            prefix = (br.acc >> np.arange(br.nbits-1, -1, -1)) & 1
            bits = np.concatenate((prefix.astype(np.uint8), bits))
        br.nbits = bits.size-needed
        br.acc = int(np.packbits(bits[needed:])[0]) >> (8-br.nbits) if br.nbits else 0
        return bits[:needed].reshape(n,bitcount) @ (1 << np.arange(bitcount-1,-1,-1,dtype=np.uint16))

def morton(x, y):
    z = 0
    for i in range(16):
        z |= ((x >> i) & 1) << (2*i)
        z |= ((y >> i) & 1) << (2*i+1)
    return z

def spatial_order(patches, channels, warmup_split=None):
    def key(p):
        return (p['channel'], morton(p['x']+p['w']//2, p['y']+p['h']//2), p['cell_size'])
    if warmup_split is None:
        return patches[:channels] + sorted(patches[channels:], key=key)
    return patches[:channels] + sorted(patches[channels:warmup_split], key=key) + sorted(patches[warmup_split:], key=key)
