import json,time,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from pbc4_experimental import registry,refine
from skimage.metrics import structural_similarity
D=Path("data")
A=json.loads(Path("hf_exp/pbc4_experimental/archive.json").read_text())
OUT=Path("refine4/warp_pilot");OUT.mkdir(exist_ok=True)
def metric(rgb,rec):
    err=0
    for y in range(0,len(rgb),128):
        d=rgb[y:y+128].astype(np.float32)-rec[y:y+128]
        err+=np.sum(d*d,dtype=np.float64)
    mse=err/rgb.size
    return float(10*np.log10(65025/mse)),float(mse)
def run():
    dummy=np.random.default_rng(42).integers(0,256,(96,128,3),dtype=np.uint8)
    for v in ("warp_project3","warp_ink"):
        stats={};b=refine.encode(dummy,2500,v,.45,stats)
        assert hashlib.sha256(refine.decode(b,True).tobytes()).hexdigest()==stats["canvas_sha256"]
    rows=[]
    for name in ("googlewiki.png","flower.jpg","coast.jpg"):
        rgb=np.array(ImageOps.exif_transpose(Image.open(D/name)).convert("RGB"))
        anchors=[r for r in A["images"][name]["rows"] if r["codec"]=="PBC3" and r["variant"] in ("compression","balanced")]
        for anchor in anchors:
            n=anchor["bytes"];f=registry.decide(rgb,n)
            for v in ("warp_project3","warp_ink"):
                stats={};t=time.perf_counter();b=refine.encode(rgb,n,v,f,stats);enc=time.perf_counter()-t
                t=time.perf_counter();rec=refine.decode(b);dec=time.perf_counter()-t
                p,m=metric(rgb,rec)
                row=dict(image=name,variant=v,preset=anchor["variant"],target=n,bytes=len(b),psnr=p,mse=m,enc=enc,dec=dec,stats=stats)
                rows.append(row);(OUT/"rows.json").write_text(json.dumps(rows,indent=2))
                (OUT/f"{Path(name).stem}-{anchor['variant']}-{v}.bin").write_bytes(b)
                print(name,anchor["variant"],v,len(b),round(p,3),round(p-anchor["psnr"],3),round(enc,3),round(dec,3),flush=True)
if __name__=="__main__":run()
