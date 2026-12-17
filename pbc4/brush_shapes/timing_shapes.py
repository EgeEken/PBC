"""Warm, serial RGB decode comparisons at canonical compression and HQ budgets."""
import hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from PIL import AvifImagePlugin
from report import read,select,NAMES
import codec_shapes as shapes
import macro
from rd_sweep import decode_point

def main():
    AvifImagePlugin.DEFAULT_MAX_THREADS=1
    rows,_=read();chosen=select(rows)[0]["series"];result=[]
    for name in NAMES[:3]:
        rr=[r for r in rows if r["image"]==name]
        for p in ("compression","high_quality"):
            curr=next(r for r in rr if r["series"]==chosen and r["preset"]==p)
            avif=min((r for r in rr if r["series"]=="AVIF"),key=lambda r:abs(r["psnr"]-curr["psnr"]))
            for role,r in [("current",curr),("router",next(r for r in rr if r["series"]=="shape-router" and r["preset"]==p)),("avif",avif)]:
                b=(Path(r["root"])/r["file"]).read_bytes()
                if r["series"]=="AVIF":fn=lambda b:np.asarray(decode_point(b,"AVIF"))
                elif r["series"].startswith("shape-"):fn=shapes.decode
                else:fn=lambda b:macro.decode(b,fast_path=True)
                a=fn(b);assert hashlib.sha256(a.tobytes()).hexdigest()==r["rgb_sha256"]
                ts=[]
                for _ in range(3):
                    t=time.perf_counter();a=fn(b);ts.append((time.perf_counter()-t)*1000)
                assert hashlib.sha256(a.tobytes()).hexdigest()==r["rgb_sha256"]
                result.append(dict(image=name,preset=p,role=role,series=r["series"],setting=r["setting"],psnr=r["psnr"],bytes=r["bytes"],median_ms=statistics.median(ts),trials_ms=ts))
            print(name,p,[(r["role"],round(r["median_ms"],2)) for r in result[-3:]],flush=True)
    Path("shape4/run/timing.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
