"""Re-time the current candidate after exact-stream fitting optimizations."""
import json,time,hashlib
import numpy as np
from pbc4_experimental import registry,refine,refine_speed,macro,warped
from bench import source,DIR

def main():
    dummy=np.random.default_rng(42).integers(0,256,(96,128,3),dtype=np.uint8)
    for m in (refine,refine_speed):m.decode(m.encode(dummy,2500,"layered35",.45))
    a=np.zeros((600,600),np.int16)
    refine_speed.integral_samples(warped.integral(a),macro._knots(600,30,128),macro._knots(600,30,128))
    a=a.astype(np.uint8);refine_speed.integral_samples(warped.integral(a),macro._knots(600,30,128),macro._knots(600,30,128))
    rows=json.loads((DIR/"rows.json").read_text())
    # Correct the first paired timing, where the optimized integral JIT was cold.
    r=next(r for r in rows if r["image"]=="googlewiki.png" and r["codec"]=="PBC4_LAYERED" and r["variant"]=="compression")
    rgb=source(r["image"]);n=r["target_bytes"];f=registry.decide(rgb,n)
    t0=[];t1=[]
    for trial in range(2):
        for mod in ((refine,refine_speed) if trial==0 else (refine_speed,refine)):
            t=time.perf_counter();b=mod.encode(rgb,n,"layered35",f);elapsed=time.perf_counter()-t
            assert hashlib.sha256(b).hexdigest()==r["stream_sha256"]
            (t0 if mod is refine else t1).append(elapsed)
    p=DIR/"speed_trial.json";res=json.loads(p.read_text())
    res[0]=dict(image=r["image"],preset=r["variant"],before=t0,after=t1,ratio=float(np.median(t1)/np.median(t0)))
    p.write_text(json.dumps(res,indent=2))
    print("Rewarmed pair",res[0],flush=True)

    refreshed=[]
    for r in rows:
        if r["codec"]!="PBC4_LAYERED" or "error" in r:continue
        rgb=source(r["image"]);n=r["target_bytes"];enc=[]
        for _ in range(2 if r["variant"] in ("compression","high_quality") else 1):
            t=time.perf_counter()
            fraction=registry.decide(rgb,n)
            b=refine_speed.encode(rgb,n,"layered35",fraction)
            enc.append(time.perf_counter()-t)
            assert hashlib.sha256(b).hexdigest()==r["stream_sha256"],(r["image"],r["variant"])
        r2=dict(r,encode_seconds=float(np.median(enc)),encode_trials=enc,
                timing_scope=f"Refinement optimized · {len(enc)} serial encode; prior 3-decode median (identical stream)")
        refreshed.append(r2);(DIR/"refreshed.json").write_text(json.dumps(refreshed,indent=2))
        print(r["image"],r["variant"],f"{r['encode_seconds']:.3f} → {r2['encode_seconds']:.3f}s",flush=True)
if __name__=="__main__":main()
