"""Measure AVIF speed=6 near the candidate's actual native PSNR (no timing of search)."""
import json,io,time,math
from pathlib import Path
import numpy as np
from PIL import Image,AvifImagePlugin
from bench import IMAGES,source,save_point,DIR,metric
AvifImagePlugin.DEFAULT_MAX_THREADS=1
A=json.loads(Path("hf_exp/pbc4_experimental/archive.json").read_text())

def run_point(rgb,name,fmt,q):
    im=Image.fromarray(rgb)
    params={"q":q,"subsampling":"4:2:0"}
    buf=io.BytesIO();t=time.perf_counter()
    if fmt=="AVIF":
        params["speed"]=6
        im.save(buf,format=fmt,quality=q,speed=6,max_threads=1,subsampling="4:2:0")
        p=f"s6q{q}"
    else:
        params["optimize"]=False
        im.save(buf,format=fmt,quality=q,optimize=False,subsampling=2);p=f"q{q}-fresh"
    enc=time.perf_counter()-t;b=buf.getvalue();dec=[];rec=None
    for _ in range(3):
        t=time.perf_counter()
        with Image.open(io.BytesIO(b)) as decoded:
            out=decoded.convert("RGB");out.load()
        dec.append(time.perf_counter()-t)
        if rec is None:rec=np.asarray(out)
        else:assert np.array_equal(rec,np.asarray(out))
    return save_point(name,fmt,p,None,b,rec,[enc],dec,rgb,dict(params=params))


def main():
    primary=json.loads((DIR/"rows.json").read_text())
    out=[];matches=[]
    for name in IMAGES:
        rgb=source(name);avif={}
        points=[r for r in primary if r["image"]==name and r["codec"]=="PBC4_LAYERED" and r["variant"] in ("compression","high_quality") and "psnr" in r]
        old=[r for r in A["images"].get(name,{}).get("rows",[]) if r["codec"]=="AVIF"]
        def get(q):
            q=int(np.clip(q,0,95))
            if q not in avif:
                r=run_point(rgb,name,"AVIF",q);avif[q]=r;out.append(r)
                (DIR/"external.json").write_text(json.dumps(out,indent=2))
            return avif[q]
        for target in points:
            ps=target["psnr"]
            q=min(old,key=lambda r:abs(r["psnr"]-ps))["params"]["q"] if old else (8 if target["variant"]=="compression" else 25)
            get(q)
            for _ in range(5):
                best_q=min(avif,key=lambda k:abs(avif[k]["psnr"]-ps))
                if abs(avif[best_q]["psnr"]-ps)<=.12:break
                lows=[k for k in avif if avif[k]["psnr"]<ps];highs=[k for k in avif if avif[k]["psnr"]>=ps]
                lo=max(lows,default=-1);hi=min(highs,default=96)
                if hi-lo<=1:break
                if lo<0:q=max(0,hi-max(3,round(hi*.5)))
                elif hi>95:q=min(95,lo+max(6,round((95-lo)*.25)))
                else:q=(lo+hi)//2
                if q in avif:break
                get(q)
            best=min(avif.values(),key=lambda r:abs(r["psnr"]-ps))
            matches.append(dict(image=name,preset=target["variant"],pbc=target,nearest_avif=best,psnr_difference=best["psnr"]-ps))
        # Fill sparse JPEG curves on images without historical external-codec data.
        if not any(r["codec"]=="JPEG" for r in A["images"].get(name,{}).get("rows",[])):
            for q in (5,10,20,40,70,95):
                out.append(run_point(rgb,name,"JPEG",q));(DIR/"external.json").write_text(json.dumps(out,indent=2))
        (DIR/"avif_matches.json").write_text(json.dumps(matches,indent=2))
if __name__=="__main__":main()
