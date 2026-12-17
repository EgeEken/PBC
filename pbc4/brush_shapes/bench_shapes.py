import argparse,json,hashlib,time,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from PIL import Image,ImageOps
import numpy as np
import codec_shapes as codec
import macro,budget
from bench import metrics

def worker(job):
    name,points,variant,source,model,out=job
    src=np.array(ImageOps.exif_transpose(Image.open(source/name)).convert("RGB"))
    h,w=src.shape[:2];root=out/Path(name).stem;root.mkdir(exist_ok=True,parents=True)
    m=np.load(model);rows=[]
    for preset,target in points:
        row=dict(image=name,preset=preset,target_bytes=target,setting="shape-"+variant,width=w,height=h)
        try:
            t=time.perf_counter();fraction=budget.decide(src,target,m);stats={}
            b=macro.encode(src,target,"fovea_full",fraction,stats=stats) if variant=="control" else codec.encode(src,target,variant,fraction,stats)
            enc=(time.perf_counter()-t)*1000
            decode=(lambda b:macro.decode(b,fast_path=True)) if variant=="control" else codec.decode
            t=time.perf_counter();rec=decode(b);dec=(time.perf_counter()-t)*1000
            assert len(b)<=target and rec.shape==src.shape
            psnr,mse,ssim=metrics(src,rec);p=root/f"{preset}-{variant}.bin";p.write_bytes(b)
            row.update(status="ok",bytes=len(b),bpp=len(b)*8/w/h,psnr=psnr,mse=mse,ssim1024=ssim,encode_ms=enc,decode_ms=dec,base_fraction=fraction,sha256=hashlib.sha256(b).hexdigest(),rgb_sha256=hashlib.sha256(rec.tobytes()).hexdigest(),path=str(p.relative_to(out)),stats=stats)
            print(name,preset,variant,len(b),round(psnr,3),round(enc),round(dec),flush=True)
        except Exception as e:
            row.update(status="error",error=repr(e));print(name,preset,variant,repr(e),flush=True)
        rows.append(row)
        (root/f"{variant}.json").write_text(json.dumps(rows,indent=2))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--images",type=Path,required=True);p.add_argument("--previous",type=Path,required=True);p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=5);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    prev=json.loads(a.previous.read_text());jobs=[]
    for name in ("googlewiki.png","flower.jpg","coast.jpg","cat.jpg","seagull.jpg"):
        points=[(r["preset"],r["target_bytes"]) for r in prev if r["image"]==name and r["setting"]=="macro-fovea_full-budget" and r["status"]=="ok"]
        points.sort(key=lambda p:p[1])
        extra=[("extreme",max(500,round(points[0][1]/2)))]
        if len(points)==4:
            extra += [(r["preset"],r["target_bytes"]) for r in prev if r["image"]==name and r["setting"]=="macro-fovea_full-0.45" and r["target_bytes"]>points[-1][1] and r["preset"].startswith("extended")]
        # Full curves at both ends on three primary images; all variants at canonical anchors.
        for v in (*codec.VARIANTS,"control"):
            q=points+extra if v in ("control","router","curved","stencil","straight") else points
            if v=="control":q=extra
            jobs.append((name,sorted(set(q),key=lambda p:p[1]),v,a.images,a.model,a.out))
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(worker,j) for j in jobs]):
            rows.extend(fut.result());(a.out/"rows.json").write_text(json.dumps(rows,indent=2))
