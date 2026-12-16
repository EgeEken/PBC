"""Reproduce the previous libavif 1.3.0 quality ladder without changing other codecs."""
import argparse,io,time,json,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image,ImageOps,features
import numpy as np
Q=(0,1,2,3,5,7,10,15,20,25,30,40,50,60,70,80,85,90,95,98,100)
def worker(args):
    name,images,root=args
    im=ImageOps.exif_transpose(Image.open(images/name)).convert("RGB")
    if features.version("avif")!="1.3.0":raise RuntimeError("expected libavif 1.3.0")
    manifest=[]
    for q in Q:
        buf=io.BytesIO()
        start=time.perf_counter();im.save(buf,format="AVIF",quality=q,speed=8,subsampling="4:2:0",max_threads=1)
        enc=(time.perf_counter()-start)*1000
        data=buf.getvalue();path=f"{Path(name).stem}/avif13-q{q}.bin"
        (root/path).write_bytes(data)
        manifest.append(dict(image=name,codec="AVIF",setting=f"q{q} (libavif 1.3.0)",canonical=True,
            params=dict(q=q,libavif="1.3.0"),bytes=len(data),bpp=8*len(data)/(im.width*im.height),encode_ms=enc,
            width=im.width,height=im.height,sha256=hashlib.sha256(data).hexdigest(),
            stream=path,source_rgb_sha256=hashlib.sha256(np.asarray(im).tobytes()).hexdigest()))
    print(name,len(manifest),"AVIF 1.3.0",flush=True)
    (root/Path(name).stem/"avif13.json").write_text(json.dumps(manifest,indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--images",type=Path,required=True);ap.add_argument("--run",type=Path,required=True)
    a=ap.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,[(name,a.images,a.run) for name in ("googlewiki.png","flower.jpg","coast.jpg")]))
