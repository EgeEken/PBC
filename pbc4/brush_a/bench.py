"""Reproduce the native matched-rate brush experiment on the frozen RD inputs."""
import argparse,csv,hashlib,json,math,os,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from skimage.metrics import structural_similarity
import codec
import macro
from train import Policy

def metrics(src,rec):
    err=0.
    for y in range(0,len(src),128):
        d=src[y:y+128].astype(np.float32)-rec[y:y+128]
        err+=float(np.sum(d*d,dtype=np.float64))
    mse=err/src.size
    ims=[]
    for a in (src,rec):
        im=Image.fromarray(a);im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        ims.append(np.asarray(im))
    ssim=float(structural_similarity(*ims,channel_axis=2,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
    return (10*math.log10(65025/mse) if mse else None),mse,ssim

def worker(job):
    name,anchors,source,run,model=job
    src=np.array(ImageOps.exif_transpose(Image.open(source/name)).convert("RGB"))
    h,w=src.shape[:2];root=run/Path(name).stem;root.mkdir(exist_ok=True,parents=True)
    policy=Policy(model)
    rows=[]
    # Warm both paths in this process without including JIT build overhead in measurements.
    dummy=np.tile(np.arange(32,dtype=np.uint8)[None,:,None],(32,1,3))
    for module,variant in ((codec,"rect"),(macro,"palette_full")):
        b=module.encode(dummy,600,variant);module.decode(b)
    for anchor in anchors:
        target=anchor["bytes"];preset=anchor["setting"]
        configs=[
            ("macro","base",1.,False),("macro","palette_full",.45,False),
            ("macro","palette_full",.65,False),("macro","fovea_full",.45,False),
            ("macro","fovea_full",.65,False),("macro","adaptive",.45,False),
            ("macro","native",.35,False),("macro","palette_full",.45,True)
        ]
        if preset=="compression":
            configs += [("small",v,.45,False) for v in ("base","rect","ellipse","focus","luma","splat")]
            configs += [("macro","ellipse",.45,False),("macro","ternary",.45,False)]
        if preset.startswith("extended"):
            configs=[("macro","palette_full",.45,False),("macro","fovea_full",.45,False),("macro","palette_full",.45,True)]
        for family,v,f,learned in configs:
            engine=macro if family=="macro" else codec
            tag=f"{family}-{v}-{f:.2f}"+("-learned" if learned else "")
            path=root/f"{preset}-{tag}.bin"
            try:
                s={};t=time.perf_counter()
                b=engine.encode(src,target,v,f,policy=policy if learned else None,stats=s) if family=="macro" else engine.encode(src,target,v,f,stats=s)
                enc=1000*(time.perf_counter()-t)
                t=time.perf_counter();rec=engine.decode(b);dec=1000*(time.perf_counter()-t)
                if rec.shape!=src.shape or len(b)>target:raise ValueError("dimension or budget mismatch")
                path.write_bytes(b)
                psnr,mse,ssim=metrics(src,rec)
                row=dict(image=name,preset=preset,target_bytes=target,family=family,variant=v,base_fraction=f,learned=learned,setting=tag,bytes=len(b),bpp=len(b)*8/(w*h),psnr=psnr,mse=mse,ssim1024=ssim,encode_ms=enc,decode_ms=dec,width=w,height=h,sha256=hashlib.sha256(b).hexdigest(),rgb_sha256=hashlib.sha256(rec.tobytes()).hexdigest(),path=str(path.relative_to(run)),stats=s,status="ok")
            except Exception as e:
                row=dict(image=name,preset=preset,target_bytes=target,family=family,variant=v,base_fraction=f,learned=learned,setting=tag,status="error",error=str(e))
            rows.append(row)
            (root/"rows.json").write_text(json.dumps(rows,indent=2))
            if row["status"]=="ok":print(name,preset,tag,row["bytes"],round(row["psnr"],2),round(row["ssim1024"],4),flush=True)
            else:print(name,preset,tag,row["error"],flush=True)
    return rows

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--images",type=Path,required=True);ap.add_argument("--baseline",type=Path,required=True);ap.add_argument("--run",type=Path,required=True);ap.add_argument("--model",type=Path,required=True);ap.add_argument("--workers",type=int,default=3)
    a=ap.parse_args();a.run.mkdir(exist_ok=True,parents=True);rows=json.loads(a.baseline.read_text())
    jobs=[]
    for name in ("googlewiki.png","flower.jpg","coast.jpg"):
        anchors=[r for r in rows if r["image"]==name and r["codec"]=="PBC3.1" and r["canonical"]]
        hq=anchors[-1]["bytes"]
        anchors.extend([dict(setting="extended2x",bytes=hq*2),dict(setting="extended4x",bytes=hq*4)])
        jobs.append((name,anchors,a.images,a.run,a.model))
    all_rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(worker,j) for j in jobs]):
            all_rows.extend(fut.result())
            (a.run/"rows.json").write_text(json.dumps(all_rows,indent=2))
            keys=sorted(set().union(*(r.keys() for r in all_rows)))
            with (a.run/"results.csv").open("w") as f:
                cw=csv.DictWriter(f,fieldnames=keys);cw.writeheader();cw.writerows([{**r,"stats":json.dumps(r.get("stats"))} for r in all_rows])
