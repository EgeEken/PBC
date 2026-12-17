import json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageOps
import numpy as np
from budget import decide
from bench import metrics
import macro

def run(name):
    refs=json.loads(Path("rd4/run/rows.json").read_text())
    out=Path("brush4/run")/Path(name).stem
    src=np.array(ImageOps.exif_transpose(Image.open(Path("data")/name)).convert("RGB"));h,w=src.shape[:2]
    anchors=[r for r in refs if r["image"]==name and r["codec"]=="PBC3.1" and r["canonical"]]
    if not anchors:
        anchors=[dict(setting=r["preset"],bytes=r["bytes"]) for r in json.load(open(out/"holdout.json")) if r["family"]=="PBC3.1"]
    model=np.load("brush4/learned/budget.npz");rows=[]
    for a in anchors:
        target=a["bytes"];tag="macro-fovea_full-budget"
        s={};t=time.perf_counter();fraction=decide(src,target,model);b=macro.encode(src,target,"fovea_full",fraction,stats=s);et=1000*(time.perf_counter()-t)
        t=time.perf_counter();rec=macro.decode(b);dt=1000*(time.perf_counter()-t)
        p,m,ss=metrics(src,rec);path=out/f"{a['setting']}-{tag}.bin";path.write_bytes(b)
        row=dict(image=name,preset=a["setting"],target_bytes=target,family="macro",variant="fovea_full",base_fraction=fraction,learned=True,learned_budget=True,setting=tag,bytes=len(b),bpp=8*len(b)/(w*h),psnr=p,mse=m,ssim1024=ss,encode_ms=et,decode_ms=dt,width=w,height=h,sha256=hashlib.sha256(b).hexdigest(),rgb_sha256=hashlib.sha256(rec.tobytes()).hexdigest(),path=f"{out.name}/{path.name}",stats=s,status="ok")
        rows.append(row);print(name,a["setting"],fraction,len(b),round(p,3),flush=True)
        (out/"budget_eval.json").write_text(json.dumps(rows,indent=2))
    return rows

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as p:list(p.map(run,("googlewiki.png","flower.jpg","coast.jpg","cat.jpg","seagull.jpg")))
