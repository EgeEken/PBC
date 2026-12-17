"""Verify every saved macro stream using the independent fast synthesis path."""
import hashlib,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from timing import load_all
import macro

def worker(job):
    name,rows=job;passed=[];failed=[]
    for r in rows:
        try:
            b=(Path("brush4/run")/r["path"]).read_bytes()
            a=macro.decode(b,fast_path=True)
            actual=hashlib.sha256(a.tobytes()).hexdigest()
            if actual!=r["rgb_sha256"]:raise ValueError("RGB hash mismatch")
            passed.append(r["path"])
        except Exception as e:failed.append([r["path"],str(e)])
    print(name,len(passed),len(failed),flush=True)
    return passed,failed

if __name__=="__main__":
    r=[r for r in load_all() if r["family"]=="macro"]
    names=sorted({x["image"] for x in r})
    with ProcessPoolExecutor(max_workers=3) as p:result=list(p.map(worker,[(n,[x for x in r if x["image"]==n]) for n in names]))
    passed=sum([x[0] for x in result],[]);failed=sum([x[1] for x in result],[])
    Path("brush4/run/fast_verification.json").write_text(json.dumps(dict(total=len(r),passed=len(passed),failed=failed),indent=2))
    print("verified",len(passed),"failed",len(failed),flush=True)
