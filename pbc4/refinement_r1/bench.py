"""Fresh serial native-resolution benchmark, no PBC4 targets below compression."""
import hashlib,io,json,math,random,time,platform
from pathlib import Path
import numpy as np
from numba import njit
from PIL import Image,ImageOps,AvifImagePlugin
from skimage.metrics import structural_similarity
from PBC3 import PBC3,preload_numba
from pbc3_types import PBC3Config
from pbc4_experimental import registry,refine
from pilot import metric

IMAGES=("googlewiki.png","flower.jpg","coast.jpg","cat.jpg","seagull.jpg","monkey.png","sunset.jpg")
CODES=("PBC3","PBC4A","PBC4_PROJECT","PBC4_WARP","PBC4_INK","PBC4_LAYERED")
DIR=Path("refine4/run");DIR.mkdir(exist_ok=True,parents=True)
DATA=Path("data")
AvifImagePlugin.DEFAULT_MAX_THREADS=1
PRESETS=registry.PRESETS
SHA=lambda b:hashlib.sha256(b).hexdigest()


def source(name):
    return np.array(ImageOps.exif_transpose(Image.open(DATA/name)).convert("RGB"))

def encode3(rgb,p):
    cfg=getattr(PBC3Config,p)(compute_final_mse=False,learned_filler_model_path=str(Path("hf_exp/patch_policy.npz").resolve()))
    return PBC3.compress(Image.fromarray(rgb),cfg).data

def decode3(b):return np.asarray(PBC3.decompress(b).image.convert("RGB"))

@njit(cache=True)
def edges(a,b):
    # Native-resolution sampled luminance gradients; no blur/resize metric.
    h,w=a.shape[:2];step=max(1,int(math.sqrt(h*w/1_000_000)))
    err=0.;false=0;flat=0;n=0
    for y in range(0,h-1,step):
        for x in range(0,w-1,step):
            v=0.;r=0.
            for c,weight in ((0,.299),(1,.587),(2,.114)):
                v+=weight*(abs(np.int32(a[y,x,c])-np.int32(a[y,x+1,c]))+abs(np.int32(a[y,x,c])-np.int32(a[y+1,x,c])))
                r+=weight*(abs(np.int32(b[y,x,c])-np.int32(b[y,x+1,c]))+abs(np.int32(b[y,x,c])-np.int32(b[y+1,x,c])))
            if v<=4:
                flat+=1
                if r>20:false+=1
            err+=abs(v-r);n+=1
    return err/max(1,n),false/max(1,flat)

def metrics(rgb,rec):
    psnr,mse=metric(rgb,rec)
    imgs=[]
    for a in (rgb,rec):
        im=Image.fromarray(a);im.thumbnail((1024,1024),Image.Resampling.LANCZOS);imgs.append(np.asarray(im))
    ssim=float(structural_similarity(*imgs,channel_axis=2,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
    edge,false=edges(rgb,rec)
    return dict(psnr=psnr,mse=mse,ssim1024=ssim,edge_mae=edge,false_edge_fraction=false)

def timing(rgb,codec,p,target):
    encs=[];decs=[];first=None;rec=None
    # All measured at least once; repeat Compression and HQ encodes. Decoder
    # gets three independent warm calls for every point.
    count=2 if p in ("compression","high_quality") else 1
    for _ in range(count):
        t=time.perf_counter();b=encode3(rgb,p) if codec=="PBC3" else registry.encode(rgb,target,codec);encs.append(time.perf_counter()-t)
        if first is None:first=b
        elif b!=first:raise ValueError("non-deterministic stream")
    for _ in range(3):
        t=time.perf_counter();r=decode3(first) if codec=="PBC3" else registry.decode(first);decs.append(time.perf_counter()-t)
        if rec is None:rec=r
        elif not np.array_equal(rec,r):raise ValueError("non-deterministic output")
    assert rgb.shape==rec.shape and (codec=="PBC3" or len(first)<=target)
    return first,rec,encs,decs

def save_point(name,codec,p,tar,b,rec,enc,dec,rgb,extra=None):
    row=dict(image=name,codec=codec,variant=p,bytes=len(b),bpp=len(b)*8/(rgb.shape[0]*rgb.shape[1]),
        encode_seconds=float(np.median(enc)),decode_seconds=float(np.median(dec)),
        timing_scope=f"Refinement · serial, {len(enc)} encode / {len(dec)} decode trials",
        encode_trials=enc,decode_trials=dec,stream_sha256=SHA(b),rgb_sha256=SHA(rec.tobytes()),**metrics(rgb,rec))
    if codec.startswith("PBC4"):row["target_bytes"]=tar
    if extra:row.update(extra)
    root=DIR/Path(name).stem;root.mkdir(exist_ok=True)
    (root/f"{codec}-{p}.bin").write_bytes(b)
    print(name,p,codec,len(b),round(row["psnr"],3),round(row["encode_seconds"],3),round(row["decode_seconds"],3),flush=True)
    return row

def run():
    rows=[];rng=random.Random(741)
    preload_numba()
    for c in CODES[1:]:registry.warm(c)
    for name in IMAGES:
        rgb=source(name)
        sizes={p:len(encode3(rgb,p)) for p in PRESETS}
        targets=registry.targets(sizes)
        # Preserve the exact measured target and randomize each preset codec order.
        for p in PRESETS:
            order=list(CODES);rng.shuffle(order)
            for codec in order:
                try:
                    b,rec,enc,dec=timing(rgb,codec,p,targets[p])
                    row=save_point(name,codec,p,targets[p],b,rec,enc,dec,rgb)
                except Exception as e:
                    row=dict(image=name,codec=codec,variant=p,error=str(e))
                    print("ERROR",row,flush=True)
                rows.append(row);(DIR/"rows.json").write_text(json.dumps(rows,indent=2))
    (DIR/"metadata.json").write_text(json.dumps(dict(system=platform.platform(),python=platform.python_version(),numpy=np.__version__,images=IMAGES,codes=CODES),indent=2))

if __name__=="__main__":run()
