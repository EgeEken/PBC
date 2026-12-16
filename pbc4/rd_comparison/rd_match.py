"""Refine PBC4 actual rate around each shipped PBC3.1 preset."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from PIL import Image,ImageOps
from skimage.metrics import structural_similarity
import numpy as np
from rd_sweep import IMAGES,normalized,mse,encode_point,decode_point

def match(root,source_dir,model):
    rows=json.loads((root/"rows.json").read_text())
    for name in IMAGES:
        src=ImageOps.exif_transpose(Image.open(source_dir/name)).convert("RGB")
        rgb=np.asarray(src); shrunk=normalized(src)
        warm=src.copy(); warm.thumbnail((160,160))
        decode_point(encode_point(warm,np.asarray(warm),"PBC4.0",dict(q=8,levels=6,base_only=False),model),"PBC4.0")
        for a in [r for r in rows if r["image"]==name and r["codec"]=="PBC3.1" and r["canonical"]]:
            for attempt in range(5):
                p=sorted([r for r in rows if r["image"]==name and r["codec"]=="PBC4.0" and not r["params"]["base_only"]],key=lambda r:r["params"]["q"])
                closest=min(p,key=lambda r:abs(math.log(r["bytes"]/a["bytes"])))
                if abs(closest["bytes"]/a["bytes"]-1)<=.025:
                    break
                brackets=[(u,v) for u,v in zip(p,p[1:]) if (u["bytes"]-a["bytes"])*(v["bytes"]-a["bytes"])<0 and v["params"]["q"]-u["params"]["q"]>1]
                if not brackets:
                    break
                u,v=min(brackets,key=lambda pair:abs(math.log(pair[0]["bytes"]/a["bytes"]))+abs(math.log(pair[1]["bytes"]/a["bytes"])))
                f=(math.log(a["bytes"])-math.log(u["bytes"]))/(math.log(v["bytes"])-math.log(u["bytes"]))
                lo,hi=u["params"]["q"],v["params"]["q"]
                q=max(lo+1,min(hi-1,round(math.exp(math.log(lo)+f*math.log(hi/lo)))))
                params=dict(q=q,levels=6,base_only=False)
                start=time.perf_counter(); stream=encode_point(src,rgb,"PBC4.0",params,model); enc=(time.perf_counter()-start)*1000
                start=time.perf_counter(); rec=decode_point(stream,"PBC4.0"); dec=(time.perf_counter()-start)*1000
                arr=np.asarray(rec); err=mse(rgb,arr)
                ssim=float(structural_similarity(shrunk,normalized(rec),channel_axis=2,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
                path=f"{Path(name).stem}/match-{q}.bin"
                (root/path).write_bytes(stream)
                rows.append(dict(image=name,codec="PBC4.0",setting=f"step {q} (rate probe)",canonical=False,
                    params=params,bytes=len(stream),bpp=8*len(stream)/(src.width*src.height),
                    psnr=10*math.log10(65025/err) if err else None,mse=err,ssim1024=ssim,
                    encode_ms=enc,decode_ms=dec,width=src.width,height=src.height,sha256=hashlib.sha256(stream).hexdigest(),
                    rgb_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),stream=path))
            print(name,a["setting"],a["bytes"],closest["setting"],closest["bytes"],flush=True)
    (root/"rows.json").write_text(json.dumps(rows,indent=2))
    with (root/"results.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader()
        w.writerows([{**r,"params":json.dumps(r["params"],sort_keys=True)} for r in rows])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();match(a.out,a.images,a.model)
