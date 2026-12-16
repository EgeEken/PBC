"""Dense, native-resolution RD comparison of the frozen PBC 3.1.3 and PBC4 pass 1."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, AvifImagePlugin, features
from skimage.metrics import structural_similarity
from numba import njit
from PBC3 import PBC3
from pbc3_types import PBC3Config
from pbc4.codec import encode, decode

IMAGES = ("googlewiki.png", "flower.jpg", "coast.jpg")
PRESETS = ("compression", "balanced", "quality", "high_quality")
PBC4_STEPS = (1,4,8,12,16,24,32,48,64,96,128,192,256,384,512,640,768,896,1024,1280,1536,2048,3072,4096,8192)
AVIF_Q = (0,1,2,3,5,7,10,15,20,25,30,40,50,60,70,80,85,90,95,98,100)
JPEG_Q = (1,2,3,5,7,10,15,20,25,30,40,50,60,70,80,85,90,95,98,100)

@njit(cache=True)
def mse(a,b):
    s=0.
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            for c in range(3):
                d=np.int32(a[y,x,c])-np.int32(b[y,x,c])
                s+=d*d
    return s/a.size

def normalized(im):
    x=im.copy()
    x.thumbnail((1024,1024),Image.Resampling.LANCZOS)
    return np.asarray(x)

def settings():
    for preset in PRESETS:
        yield ("PBC3.1",preset,dict(preset=preset),True)
    for preset, counts in (("compression",(0,5,15,30,75,100)),("balanced",(10,25,100)),
                           ("quality",(10,25,100)),("high_quality",(5,10,40,80))):
        for p in counts:
            yield ("PBC3.1",f"{preset} p{p}",dict(preset=preset,patch_count=p),False)
    for q in PBC4_STEPS:
        yield ("PBC4.0",f"step {q}",dict(q=q,levels=6,base_only=False),True)
    for level in (6,8):
        for q in (64,128,256,512,1024,2048,4096,8192):
            yield ("PBC4.0",f"LL-only L{level} step {q}",dict(q=q,levels=level,base_only=True),False)
    for q in JPEG_Q:
        yield ("JPEG",f"q{q}",dict(q=q),True)
    for q in AVIF_Q:
        yield ("AVIF",f"q{q}",dict(q=q),True)

def encode_point(src,rgb,codec,params,model):
    if codec=="PBC3.1":
        cfg=getattr(PBC3Config,params["preset"])(learned_filler_model_path=model,compute_final_mse=False,
            **{k:v for k,v in params.items() if k!="preset"})
        return PBC3.compress(src,config=cfg).data
    if codec=="PBC4.0":
        return encode(rgb,params["q"],params["levels"],base_only=params["base_only"])
    stream=io.BytesIO()
    if codec=="JPEG":
        src.save(stream,format="JPEG",quality=params["q"],optimize=True,subsampling=2)
    else:
        src.save(stream,format="AVIF",quality=params["q"],speed=8,subsampling="4:2:0",max_threads=1)
    return stream.getvalue()

def decode_point(data,codec):
    if codec=="PBC3.1":
        return PBC3.decompress(data).image.convert("RGB")
    if codec=="PBC4.0":
        return Image.fromarray(decode(data))
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("RGB")

def worker(args):
    image,images,out,model=args
    AvifImagePlugin.DEFAULT_MAX_THREADS=1
    root=Path(out)/Path(image).stem
    root.mkdir(exist_ok=True,parents=True)
    src=ImageOps.exif_transpose(Image.open(Path(images)/image)).convert("RGB")
    rgb=np.asarray(src)
    shrunk=normalized(src)
    warm=src.copy()
    warm.thumbnail((160,160))
    wrgb=np.asarray(warm)
    for codec,tag,params,canonical in (("PBC3.1","warm",dict(preset="compression"),True),
                                      ("PBC4.0","warm",dict(q=8,levels=6,base_only=False),True),
                                      ("JPEG","warm",dict(q=50),True),("AVIF","warm",dict(q=50),True)):
        decode_point(encode_point(warm,wrgb,codec,params,model),codec)
    mse(rgb[:2,:2].copy(),rgb[:2,:2].copy())
    rows=[]
    for i,(codec,tag,params,canonical) in enumerate(settings()):
        start=time.perf_counter()
        stream=encode_point(src,rgb,codec,params,model)
        enc=(time.perf_counter()-start)*1000
        start=time.perf_counter()
        recon=decode_point(stream,codec)
        dec=(time.perf_counter()-start)*1000
        if recon.size!=src.size:
            raise ValueError(f"{codec}: wrong dimensions")
        rec=np.asarray(recon)
        err=mse(rgb,rec)
        if codec=="PBC4.0" and params["q"]==1 and err!=0:
            raise ValueError("lossless capacity failed")
        ssim=float(structural_similarity(shrunk,normalized(recon),channel_axis=2,data_range=255,
            gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
        filename=f"{i:03d}.bin"
        (root/filename).write_bytes(stream)
        row=dict(image=image,codec=codec,setting=tag,canonical=canonical,params=params,bytes=len(stream),
            bpp=8*len(stream)/(src.width*src.height),psnr=10*math.log10(65025/err) if err else None,
            mse=err,ssim1024=ssim,encode_ms=enc,decode_ms=dec,width=src.width,height=src.height,
            sha256=hashlib.sha256(stream).hexdigest(),rgb_sha256=hashlib.sha256(rec.tobytes()).hexdigest(),
            stream=f"{root.name}/{filename}")
        rows.append(row)
        (root/"rows.json").write_text(json.dumps(rows,indent=2))
        if i%10==0 or i==len(list(settings()))-1:
            print(image,i+1,len(list(settings())),codec,tag,len(stream),row["psnr"],flush=True)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--images",required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    root=Path(args.out)
    root.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name in IMAGES:
        file=Path(args.images)/name
        im=ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        manifest.append(dict(name=name,file_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            rgb_sha256=hashlib.sha256(np.asarray(im).tobytes()).hexdigest(),width=im.width,height=im.height))
    import PIL,numba,skimage
    meta=dict(python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,
        pillow=PIL.__version__,skimage=skimage.__version__,avif=features.version("avif"),jpeg=features.version("jpg"),
        cpu=next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),"unknown"),
        model_sha256=hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
        pbc3_revision=PBC3.CODEC_REVISION,images=manifest,workers=args.workers)
    (root/"metadata.json").write_text(json.dumps(meta,indent=2))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(worker,(im,args.images,args.out,args.model)) for im in IMAGES]):
            rows.extend(fut.result())
            print("Completed",rows[-1]["image"],len(rows),flush=True)
            (root/"rows.json").write_text(json.dumps(rows,indent=2))
            with (root/"results.csv").open("w") as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader()
                w.writerows([{**r,"params":json.dumps(r["params"],sort_keys=True)} for r in rows])
if __name__=="__main__":
    main()
