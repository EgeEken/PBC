"""Model-held-out HPT controls. Train set is fixed in train.py."""
import json,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageOps
import numpy as np
from PBC3 import PBC3
from pbc3_types import PBC3Config
import macro
from train import Policy
from bench import metrics

def run(name):
    root=Path("brush4/run")/Path(name).stem;root.mkdir(exist_ok=True,parents=True)
    im=ImageOps.exif_transpose(Image.open(Path("data")/name)).convert("RGB")
    src=np.array(im);h,w=src.shape[:2];policy=Policy("brush4/learned/priority.npz")
    rows=[]
    for preset in ("compression","high_quality"):
        t=time.perf_counter();b=PBC3.compress(im,getattr(PBC3Config,preset)(learned_filler_model_path="baseline/PBC3.2_pixel_exact/patch_policy.npz",compute_final_mse=False)).data;et=1000*(time.perf_counter()-t)
        t=time.perf_counter();rec=np.array(PBC3.decompress(b).image.convert("RGB"));dt=1000*(time.perf_counter()-t)
        target=len(b)
        for tag,v,f,m in [("PBC3.1",None,None,None),("macro-base-1.00","base",1.,None),("macro-palette_full-0.45","palette_full",.45,None),("macro-palette_full-0.45-learned","palette_full",.45,policy),("macro-fovea_full-0.45","fovea_full",.45,None),("macro-guided-0.45","guided",.45,None)]:
            s={}
            if v is not None:
                t=time.perf_counter();b=macro.encode(src,target,v,f,policy=m,stats=s);et=1000*(time.perf_counter()-t)
                t=time.perf_counter();rec=macro.decode(b);dt=1000*(time.perf_counter()-t)
            p,me,ss=metrics(src,rec);path=root/f"{preset}-{tag}.bin";path.write_bytes(b)
            r=dict(image=name,preset=preset,target_bytes=target,family="PBC3.1" if v is None else "macro",variant=v,base_fraction=f,learned=m is not None,setting=tag,bytes=len(b),bpp=8*len(b)/(w*h),psnr=p,mse=me,ssim1024=ss,encode_ms=et,decode_ms=dt,width=w,height=h,sha256=hashlib.sha256(b).hexdigest(),rgb_sha256=hashlib.sha256(rec.tobytes()).hexdigest(),path=f"{root.name}/{path.name}",stats=s,status="ok")
            rows.append(r);print(name,preset,tag,len(b),round(p,3),flush=True)
            (root/"holdout.json").write_text(json.dumps(rows,indent=2))
    return rows

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as p:list(p.map(run,("cat.jpg","seagull.jpg")))
