"""Sequential, single-thread, warm decode timings; all output RGB8."""
import json,time,statistics,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import macro,codec
from rd_sweep import decode_point

def load_all():
    r=[]
    for d in Path("brush4/run").iterdir():
        if not d.is_dir():continue
        for fn in ("rows.json","guided.json","holdout.json","budget_eval.json","highrate.json"):
            p=d/fn
            if p.exists():r.extend(json.load(open(p)))
    return [x for x in r if x["status"]=="ok"]

def measure(data,fn):
    r=fn(data);_ = np.asarray(r)[0,0,0]
    times=[]
    for _ in range(3):
        t=time.perf_counter();r=fn(data);a=np.asarray(r);_ = a[0,0,0];times.append(1000*(time.perf_counter()-t))
    return times,hashlib.sha256(a.tobytes()).hexdigest()

if __name__=="__main__":
    rows=load_all();refs=json.load(open("rd4/run/rows.json"));out=[]
    for name in ("googlewiki.png","flower.jpg","coast.jpg"):
        for preset in ("compression","high_quality"):
            base=next(r for r in refs if r["image"]==name and r["codec"]=="PBC3.1" and r["setting"]==preset)
            rr=[r for r in rows if r["image"]==name and r["preset"]==preset and r["family"]=="macro" and r["variant"]!="base"]
            fixed=next(r for r in rr if r["setting"]=="macro-fovea_full-budget")
            best=max(rr,key=lambda r:r["psnr"])
            comps=[("PBC3.1",base),("PBC4 wavelet",min((r for r in refs if r["image"]==name and r["codec"]=="PBC4.0" and r["psnr"] is not None and not r["params"]["base_only"]),key=lambda r:abs(__import__("math").log(r["bytes"]/base["bytes"]))))]
            # For AVIF, nearest available native PSNR (not claimed matched if far).
            av=min((r for r in refs if r["image"]==name and r["codec"]=="AVIF"),key=lambda r:abs(r["psnr"]-best["psnr"]))
            comps += [("AVIF nearest PSNR",av)]
            for label,r in comps:
                stream=Path("rd4/run")/r["stream"];fn=lambda b,c=r["codec"]:decode_point(b,c)
                t,sha=measure(stream.read_bytes(),fn)
                if sha!=r["rgb_sha256"]:raise ValueError("baseline hash mismatch")
                out.append(dict(image=name,preset=preset,label=label,setting=r["setting"],bytes=r["bytes"],psnr=r["psnr"],times_ms=t,median_ms=statistics.median(t)))
            for label,r in (("4A best painted",best),("4A budget policy",fixed)):
                for fast_path in (False,True):
                    t,sha=measure((Path("brush4/run")/r["path"]).read_bytes(),lambda b:macro.decode(b,fast_path=fast_path))
                    if sha!=r["rgb_sha256"]:raise ValueError("candidate hash mismatch")
                    out.append(dict(image=name,preset=preset,label=label+(" · fast" if fast_path else " · reference"),setting=r["setting"],bytes=r["bytes"],psnr=r["psnr"],times_ms=t,median_ms=statistics.median(t)))
            print(name,preset,[(r["label"],round(r["median_ms"],1),round(r["psnr"],1)) for r in out[-7:]],flush=True)
    Path("brush4/run/timing.json").write_text(json.dumps(out,indent=2))
