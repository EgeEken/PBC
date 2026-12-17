import time,json,hashlib,random
from pathlib import Path
import numpy as np
from pbc4_experimental import registry,refine,refine_speed,macro,warped
from bench import source,DIR
def main():
    rng=np.random.default_rng(42)
    a=rng.integers(-255,256,(503,707),dtype=np.int16)
    integ=warped.integral(a)
    for gw,gh,cx,cy in [(2,3,42,128),(40,30,128,255),(707,503,0,0),(1,1,128,128)]:
        expected=macro._fovea_sample(a,gw,gh,cx,cy)
        got=refine_speed.integral_samples(integ,macro._knots(a.shape[1],gw,cx),macro._knots(a.shape[0],gh,cy))
        assert np.array_equal(expected,got)
    dummy=rng.integers(0,256,(96,128,3),dtype=np.uint8)
    for module in (refine,refine_speed):module.decode(module.encode(dummy,2500,"layered35",.45))
    rows=json.loads((DIR/"rows.json").read_text())
    cases=[r for r in rows if r["codec"]=="PBC4_LAYERED" and r["image"] in ("googlewiki.png","flower.jpg","coast.jpg","sunset.jpg") and r["variant"] in ("compression","high_quality")]
    results=[]
    for r in cases:
        rgb=source(r["image"]);n=r["target_bytes"];f=registry.decide(rgb,n)
        t0=[];t1=[]
        for trial in range(2):
            for module in ((refine,refine_speed) if trial==0 else (refine_speed,refine)):
                t=time.perf_counter();b=module.encode(rgb,n,"layered35",f);d=time.perf_counter()-t
                assert hashlib.sha256(b).hexdigest()==r["stream_sha256"],(r["image"],r["variant"],module.__name__)
                (t0 if module is refine else t1).append(d)
        row=dict(image=r["image"],preset=r["variant"],before=t0,after=t1,ratio=float(np.median(t1)/np.median(t0)))
        results.append(row);(DIR/"speed_trial.json").write_text(json.dumps(results,indent=2))
        print(row,flush=True)
if __name__=="__main__":main()
