import json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from bench import metrics
import macro
from train import Policy
from concurrent.futures import ProcessPoolExecutor

def run(name):
    refs=json.loads(Path("rd4/run/rows.json").read_text())
    out=Path("brush4/run")/Path(name).stem
    src=np.array(ImageOps.exif_transpose(Image.open(Path("data")/name)).convert("RGB"));h,w=src.shape[:2]
    rows=[]
    for a in [r for r in refs if r["image"]==name and r["codec"]=="PBC3.1" and r["canonical"]]:
        for fraction in (.45,.65):
            target=a["bytes"];tag=f"macro-guided-{fraction:.2f}"
            s={};t=time.perf_counter();b=macro.encode(src,target,"guided",fraction,stats=s);et=1000*(time.perf_counter()-t)
            t=time.perf_counter();rec=macro.decode(b);dt=1000*(time.perf_counter()-t)
            p,m,ss=metrics(src,rec);path=out/f"{a['setting']}-{tag}.bin";path.write_bytes(b)
            r=dict(image=name,preset=a["setting"],target_bytes=target,family="macro",variant="guided",base_fraction=fraction,learned=False,setting=tag,bytes=len(b),bpp=8*len(b)/(w*h),psnr=p,mse=m,ssim1024=ss,encode_ms=et,decode_ms=dt,width=w,height=h,sha256=hashlib.sha256(b).hexdigest(),rgb_sha256=hashlib.sha256(rec.tobytes()).hexdigest(),path=f"{out.name}/{path.name}",stats=s,status="ok")
            rows.append(r);print(name,a["setting"],tag,len(b),round(p,3),flush=True)
            (out/"guided.json").write_text(json.dumps(rows,indent=2))
    return rows

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as p:list(p.map(run,("googlewiki.png","flower.jpg","coast.jpg")))
