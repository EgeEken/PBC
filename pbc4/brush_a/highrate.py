import json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageOps
import numpy as np
from bench import metrics
import macro

def run(name):
    out=Path("brush4/run")/Path(name).stem
    src=np.array(ImageOps.exif_transpose(Image.open(Path("data")/name)).convert("RGB"));h,w=src.shape[:2];rows=[]
    for bpp in (.15,.4):
        target=round(bpp*w*h/8);preset=f"native{bpp:g}bpp"
        for v,f in (("fovea_full",.45),("adaptive",.45)):
            s={};t=time.perf_counter();b=macro.encode(src,target,v,f,stats=s);et=1000*(time.perf_counter()-t)
            t=time.perf_counter();rec=macro.decode(b);dt=1000*(time.perf_counter()-t)
            p,m,ss=metrics(src,rec);tag=f"macro-{v}-{f:.2f}";path=out/f"{preset}-{tag}.bin";path.write_bytes(b)
            r=dict(image=name,preset=preset,target_bytes=target,family="macro",variant=v,base_fraction=f,learned=False,setting=tag,bytes=len(b),bpp=8*len(b)/(w*h),psnr=p,mse=m,ssim1024=ss,encode_ms=et,decode_ms=dt,width=w,height=h,sha256=hashlib.sha256(b).hexdigest(),rgb_sha256=hashlib.sha256(rec.tobytes()).hexdigest(),path=f"{out.name}/{path.name}",stats=s,status="ok")
            rows.append(r);print(name,preset,tag,len(b),round(p,3),flush=True)
            (out/"highrate.json").write_text(json.dumps(rows,indent=2))
    return rows

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as p:list(p.map(run,("flower.jpg","coast.jpg")))
