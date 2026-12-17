"""Experimental native canvas codecs. Production PBC3 dispatch is unchanged."""
import hashlib
import json
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import macro, codec_shapes, refine

PRESETS = ("compression", "balanced", "quality", "high_quality")
EXTENDED = ("extended2x", "extended4x")
CURRENT = "PBC4_LAYERED"
FEATURED = ("PBC4A",)
# Each ID is one fixed encoding policy, not a per-point oracle.
POLICIES = {
    "PBC4A": ("PBC4-A · learned budget (previous)", "fovea_full", None),
    "PBC4A_FIXED": ("PBC4-A · foveated 45%", "fovea_full", .45),
    "PBC4A_PRIORITY": ("PBC4-A · learned priority", "palette_full", .45),
    "PBC4A_GUIDED": ("PBC4-A · canvas-guided", "guided", .45),
    "PBC4A_RECT": ("PBC4-A · rectangular palette", "palette_full", .45),
    "PBC4_RIBBON": ("PBC4-A · straight ribbon", "straight", None),
    "PBC4_CURVE": ("PBC4-A · curved ribbon", "curved", None),
    "PBC4_STENCIL": ("PBC4-A · soft stencil", "stencil", None),
    "PBC4_ROUTER": ("PBC4-A · shape router", "router", None),
    "PBC4_PROJECT": ("PBC4 · projected pigment", "project3", None),
    "PBC4_WARP": ("PBC4 · subject-adaptive initialization", "warp_project3", None),
    "PBC4_INK": ("PBC4 · contour ink", "ink", None),
    "PBC4_LAYERED": ("PBC4 · ink + projected detail (current research)", "layered35", None),
}


@lru_cache(maxsize=1)
def models():
    raw = json.loads(Path(__file__).with_name("models.json").read_text())
    return {name: {k: np.array(v["values"], dtype=v["dtype"]) for k,v in m.items()} for name,m in raw.items()}


def decide(rgb, target):
    h,w = rgb.shape[:2]
    ycc = np.ascontiguousarray(np.array(Image.fromarray(rgb).convert("YCbCr")).transpose(2,0,1))
    f = macro.saliency(ycc,ycc,max(4,round(max(w,h)/64)))
    g,hf = f[0,:,:,3],f[0,:,:,4]
    hi = np.percentile(g,90)
    xx = np.array([math.log(8*target/(w*h)+1e-8),math.log(w*h/1e6),math.log1p(float(g.mean())),
                   math.log1p(float(hf.mean())),float(np.sum(g[g>=hi])/(g.sum()+1e-8)),
                   float((g>8).mean()),math.log1p(float(g.std()))],np.float64)
    m = models()["budget"]
    v = np.r_[(xx-m["mean"])/m["std"],1]@m["weights"]
    return (.45,.65,.85)[int(np.argmin(v))]


def priority(candidates, remaining, rate):
    rows = []
    for score,key,mse,mae,bias,grad,hf,spread in candidates:
        c,x,y,x1,y1=key;w=x1-x;h=y1-y
        rows.append([math.log1p(score),math.log(w*h),math.log(w/h),float(c==0),math.log1p(mse),
                     math.log1p(mae),bias/(mae+1),math.log1p(grad),math.log1p(hf),math.log1p(spread),
                     math.log1p(remaining),math.log(rate+1e-8)])
    m = models()["priority"]
    x = (np.array(rows,np.float32)-m["mean"])/m["std"]
    y = np.maximum(0,x@m["w0"]+m["b0"])@m["w1"]+m["b1"]
    value = .85*y[:,0]+.15*np.log1p([c[0] for c in candidates])
    return [candidates[i] for i in np.argsort(value)[::-1]]


def targets(byte_counts):
    if set(byte_counts) != set(PRESETS) or any(not isinstance(n,int) or n<=0 for n in byte_counts.values()):
        raise ValueError("Four positive PBC3 preset byte counts required")
    # Presets are measured, not assumed strictly monotone on every image.
    floor=byte_counts["compression"]
    out={p:max(floor,byte_counts[p]) for p in PRESETS}
    out.update(extended2x=out["high_quality"]*2,extended4x=out["high_quality"]*4)
    return out


def jobs(codecs, extended=False):
    if any(c not in POLICIES for c in codecs):
        raise ValueError("Invalid PBC4 policy")
    return [(c,p,None) for c in codecs for p in PRESETS+(EXTENDED if extended else ())]


def encode(rgb, target, codec):
    if codec not in POLICIES:
        raise ValueError("Invalid PBC4 policy")
    _,variant,fraction = POLICIES[codec]
    if fraction is None:
        fraction=decide(rgb,target)
    if variant in refine.VARIANTS:
        stream=refine.encode(rgb,target,variant,fraction)
    elif variant in codec_shapes.VARIANTS:
        stream=codec_shapes.encode(rgb,target,variant,fraction)
    else:
        stream=macro.encode(rgb,target,variant,fraction,policy=priority if codec=="PBC4A_PRIORITY" else None)
    if len(stream)>target:
        raise ValueError("PBC4 exceeded target byte budget")
    return stream


def decode(stream):
    if stream[:4] in (refine.MAGIC,refine.WARP_MAGIC):
        return refine.decode(stream)
    if stream.startswith(codec_shapes.MAGIC):
        return codec_shapes.decode(stream)
    return macro.decode(stream,fast_path=True)


@lru_cache(maxsize=len(POLICIES))
def warm(codec):
    # Warm the actual encoder/decoder path outside measured trials.
    y,x=np.indices((96,128))
    sample=np.stack([(x*3+y*2)%256,((x-y)**2)%256,(x*y)%256],axis=-1).astype(np.uint8)
    decode(encode(sample,2048,codec))


def roundtrip(rgb, target, codec):
    t=time.perf_counter()
    stream=encode(rgb,target,codec)
    enc=time.perf_counter()-t
    t=time.perf_counter()
    rec=decode(stream)
    dec=time.perf_counter()-t
    if rec.shape!=rgb.shape:
        raise ValueError("PBC4 changed native dimensions")
    return stream,rec,enc,dec
