"""PBC4 pass 1: reversible 5/3 lifting and progressive band packets."""
import struct
import zlib

import numpy as np
from numba import njit

HEADER = struct.Struct("<4sIIBB")
PACKET = struct.Struct("<BHBI")
MAGIC = b"P4L1"
MAX_PIXELS = 64_000_000


@njit(cache=True)
def forward_level(a, h, w):
    t = np.empty((h, w), np.int32)
    lw, hw = (w + 1) // 2, w // 2
    lh, hh = (h + 1) // 2, h // 2
    for y in range(h):
        for i in range(hw):
            t[y, lw + i] = a[y, 2*i+1] - ((a[y, 2*i] + a[y, 2*min(i+1, lw-1)]) >> 1)
        for i in range(lw):
            d = 0 if hw == 0 else (t[y, lw + max(i-1, 0)] + t[y, lw + min(i, hw-1)] + 2) >> 2
            t[y, i] = a[y, 2*i] + d
    for i in range(hh):
        for x in range(w):
            a[lh+i, x] = t[2*i+1, x] - ((t[2*i, x] + t[2*min(i+1, lh-1), x]) >> 1)
    for i in range(lh):
        for x in range(w):
            d = 0 if hh == 0 else (a[lh+max(i-1, 0), x] + a[lh+min(i, hh-1), x] + 2) >> 2
            a[i, x] = t[2*i, x] + d


@njit(cache=True)
def inverse_level(a, h, w):
    t = np.empty((h, w), np.int32)
    lw, hw = (w + 1) // 2, w // 2
    lh, hh = (h + 1) // 2, h // 2
    for i in range(lh):
        for x in range(w):
            d = 0 if hh == 0 else (a[lh+max(i-1, 0), x] + a[lh+min(i, hh-1), x] + 2) >> 2
            t[2*i, x] = a[i, x] - d
    for i in range(hh):
        for x in range(w):
            t[2*i+1, x] = a[lh+i, x] + ((t[2*i, x] + t[2*min(i+1, lh-1), x]) >> 1)
    for y in range(h):
        for i in range(lw):
            d = 0 if hw == 0 else (t[y, lw+max(i-1, 0)] + t[y, lw+min(i, hw-1)] + 2) >> 2
            a[y, 2*i] = t[y, i] - d
        for i in range(hw):
            a[y, 2*i+1] = t[y, lw+i] + ((a[y, 2*i] + a[y, 2*min(i+1, lw-1)]) >> 1)


@njit(cache=True)
def rgb_to_planes(rgb, color):
    h, w, _ = rgb.shape
    p = np.empty((3, h, w), np.int32)
    for y in range(h):
        for x in range(w):
            r, g, b = np.int32(rgb[y, x, 0]), np.int32(rgb[y, x, 1]), np.int32(rgb[y, x, 2])
            if color:
                co = r-b
                t = b+(co >> 1)
                cg = g-t
                p[0, y, x], p[1, y, x], p[2, y, x] = t+(cg >> 1), co, cg
            else:
                p[0, y, x], p[1, y, x], p[2, y, x] = r, g, b
    return p


@njit(cache=True)
def planes_to_rgb(p, color):
    _, h, w = p.shape
    rgb = np.empty((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            a, b, c = p[0, y, x], p[1, y, x], p[2, y, x]
            if color:
                t = a - (c >> 1)
                g = c+t
                blue = t-(b >> 1)
                r = blue+b
            else:
                r, g, blue = a, b, c
            rgb[y, x, 0] = min(255, max(0, r))
            rgb[y, x, 1] = min(255, max(0, g))
            rgb[y, x, 2] = min(255, max(0, blue))
    return rgb


def shapes(h, w, levels):
    sizes = [(h, w)]
    for _ in range(levels):
        h, w = (h+1)//2, (w+1)//2
        sizes.append((h, w))
    return sizes


def bands(sizes):
    """(channel, row start/end, column start/end, scale, is_base)."""
    h, w = sizes[-1]
    result = [(c, 0, h, 0, w, len(sizes)-1, True) for c in range(3)]
    for level in range(len(sizes)-1, 0, -1):
        h, w = sizes[level-1]
        lh, lw = sizes[level]
        for y0, y1, x0, x1 in ((0,lh,lw,w), (lh,h,0,lw), (lh,h,lw,w)):
            if y0 < y1 and x0 < x1:
                result.extend((c,y0,y1,x0,x1,level,False) for c in range(3))
    return result


@njit(cache=True)
def quantize(a, step):
    h, w = a.shape
    out = np.empty(h*w, np.int16)
    nonzero = False
    k = 0
    for y in range(h):
        for x in range(w):
            v = a[y,x]
            q = (abs(v) + step//2)//step
            if q > 32767:
                raise ValueError("coefficient overflow")
            out[k] = q if v >= 0 else -q
            nonzero |= q != 0
            k += 1
    return out, nonzero


@njit(cache=True)
def pack_sparse(q):
    n = len(q)
    out = np.empty(3*n+5, np.uint8)
    i = j = 0
    while i < n:
        v = int(q[i])
        if v == 0:
            start = i
            while i < n and q[i] == 0:
                i += 1
            out[j] = 0
            j += 1
            u = i-start
        else:
            u = 2*v if v > 0 else -2*v-1
            i += 1
        while u >= 128:
            out[j] = (u & 127) | 128
            j += 1
            u >>= 7
        out[j] = u
        j += 1
    return out[:j]


@njit(cache=True)
def unpack_sparse(src, n):
    out = np.zeros(n, np.int16)
    i = j = 0
    while j < len(src) and i < n:
        run = src[j] == 0
        if run:
            j += 1
        u = 0
        shift = 0
        while True:
            if j >= len(src) or shift > 28:
                raise ValueError("invalid varint")
            b = int(src[j])
            j += 1
            u |= (b & 127) << shift
            if b < 128:
                break
            shift += 7
        if run:
            if u <= 0 or u > n-i:
                raise ValueError("invalid zero run")
            i += u
        else:
            if u <= 0 or u > 65534:
                raise ValueError("invalid coefficient")
            out[i] = -(u//2)-1 if u & 1 else u//2
            i += 1
    if i != n or j != len(src):
        raise ValueError("invalid sparse packet length")
    return out


def pack(q):
    # Dense 8/16-bit and sparse run/level modes; independently deflated only if smaller.
    if q.min() >= -128 and q.max() <= 127:
        mode, dense = 0, q.astype(np.int8).tobytes()
    else:
        mode, dense = 1, q.astype("<i2", copy=False).tobytes()
    sparse = pack_sparse(q).tobytes()
    options = [(mode, dense), (2, sparse)]
    options += [(m+3, zlib.compress(data, 1)) for m,data in options[:]]
    return min(options, key=lambda x: len(x[1]))


def unpack(mode, payload, n):
    if mode >= 3:
        if mode > 5:
            raise ValueError("invalid packet mode")
        mode -= 3
        limit = (1 if mode == 0 else 2 if mode == 1 else 3)*n+5
        d = zlib.decompressobj()
        try:
            payload = d.decompress(payload, limit+1)
        except zlib.error as exc:
            raise ValueError("invalid deflate packet") from exc
        if len(payload) > limit or not d.eof or d.unused_data or d.unconsumed_tail:
            raise ValueError("invalid deflate length")
    if mode == 2:
        return unpack_sparse(np.frombuffer(payload, np.uint8), n)
    if mode not in (0,1) or len(payload) != n*(mode+1):
        raise ValueError("invalid dense length")
    return np.frombuffer(payload, np.int8 if mode == 0 else "<i2")


def encode(rgb, quality_step=16, levels=6, allocation="scaled", color=True, base_only=False):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 RGB")
    h,w,_ = rgb.shape
    if not (1 <= h*w <= MAX_PIXELS and 0 <= levels <= 8 and 1 <= quality_step <= 65535):
        raise ValueError("invalid dimensions or parameters")
    if allocation not in ("scaled", "uniform"):
        raise ValueError("invalid allocation")
    max_levels = (max(h,w)-1).bit_length()
    levels = min(levels,max_levels)
    sizes = shapes(h,w,levels)
    p = rgb_to_planes(np.ascontiguousarray(rgb),color)
    for c in range(3):
        for sh,sw in sizes[:-1]:
            forward_level(p[c],sh,sw)
    chunks = [HEADER.pack(MAGIC,w,h,levels,int(color))]
    for i,(c,y0,y1,x0,x1,scale,base) in enumerate(bands(sizes)):
        if not base and base_only:
            break
        divisor = 2**(scale if base else scale-1) if allocation == "scaled" and scale else 1
        step = max(1, int(quality_step/divisor+0.5))
        if color and c and quality_step > 1:
            step = min(65535,max(1,int(step*1.25+0.5)))
        q, nonzero = quantize(p[c,y0:y1,x0:x1],step)
        if not base and not nonzero:
            continue
        mode,payload = pack(q)
        chunks.append(PACKET.pack(i,step,mode,len(payload)))
        chunks.append(payload)
    return b"".join(chunks)


def decode(stream, prefix=False):
    if len(stream) < HEADER.size:
        raise ValueError("truncated header")
    magic,w,h,levels,color = HEADER.unpack_from(stream)
    if magic != MAGIC or not (1 <= h*w <= MAX_PIXELS and 0 <= levels <= min(8,(max(h,w)-1).bit_length()) and color in (0,1)):
        raise ValueError("invalid header")
    sizes = shapes(h,w,levels)
    layout = bands(sizes)
    p = np.zeros((3,h,w),np.int32)
    offset = HEADER.size
    last = -1
    while offset < len(stream):
        if len(stream)-offset < PACKET.size:
            if prefix:
                break
            raise ValueError("truncated packet header")
        i,step,mode,nbytes = PACKET.unpack_from(stream,offset)
        offset += PACKET.size
        if i >= len(layout) or i <= last or (last < 2 and i != last+1) or step < 1:
            raise ValueError("invalid packet order or step")
        if nbytes > len(stream)-offset:
            if prefix:
                break
            raise ValueError("truncated packet")
        c,y0,y1,x0,x1,_,_ = layout[i]
        n = (y1-y0)*(x1-x0)
        q = unpack(mode,stream[offset:offset+nbytes],n)
        # Limit the numeric range before the inverse lifting steps.
        # RGB8/YCoCg-R source coefficients, including all quantization overshoot,
        # fit this deliberately conservative bound.
        deq = q.astype(np.int64)*step
        if np.max(np.abs(deq)) > 131072:
            raise ValueError("coefficient outside supported range")
        p[c,y0:y1,x0:x1] = deq.reshape(y1-y0,x1-x0)
        last = i
        offset += nbytes
    if last < 2:
        raise ValueError("incomplete base")
    for c in range(3):
        for sh,sw in reversed(sizes[:-1]):
            inverse_level(p[c],sh,sw)
    return planes_to_rgb(p,color)


def packet_ends(stream):
    i = HEADER.size
    while i < len(stream):
        _,_,_,n = PACKET.unpack_from(stream,i)
        i += PACKET.size+n
        yield i
