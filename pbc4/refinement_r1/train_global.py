"""Train a single whole-image policy using complete encodes of 10 small-data images."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from pbc4_experimental import registry,refine
from train import TRAIN,baseline,ridge,metric,preload_numba

TRAIN2=TRAIN+("15k_kills.png","ratedistortion.png")
ROOT=Path("refine4")
MODEL=Path("hf_exp/pbc4_experimental/refine_model.json")
V=("project3","ink","warp_project3","warp_ink")
def main():
    old=json.loads((ROOT/"training_rows.json").read_text())["base"]
    previous={(r["image"],r["bytes"]):r for r in old}
    data=[]
    preload_numba()
    for name in TRAIN2:
        rgb=np.array(ImageOps.exif_transpose(Image.open(Path("data")/name)).convert("RGB"))
        src=np.ascontiguousarray(np.array(Image.fromarray(rgb).convert("YCbCr")).transpose(2,0,1))
        _,h,w=src.shape
        for preset in ("compression","high_quality"):
            n=len(baseline(rgb,preset));fraction=registry.decide(rgb,n);rate=n*8/(w*h)
            row=dict(image=name,preset=preset,bytes=n,features=refine.global_features(src,rate).tolist())
            for v in V:
                if (name,n) in previous and v in ("project3","warp_project3"):
                    row[v]=previous[name,n]["uniform" if v=="project3" else "warped"]
                else:
                    b=refine.encode(rgb,n,v,fraction);row[v]=metric(rgb,refine.decode(b))[0]
            print(name,preset,n,*(round(row[v],3) for v in V),flush=True)
            data.append(row);(ROOT/"global_training.json").write_text(json.dumps(data,indent=2))
    m=json.loads(MODEL.read_text())
    for v in V[1:]:
        rr=[dict(image=r["image"],features=r["features"],target=r[v]-r["project3"]) for r in data]
        m[v]=ridge(rr,v,reg=8)
    # Evaluate actual chosen policy on a left-out whole image vs fixed options.
    folds=[]
    for name in TRAIN2:
        train=[r for r in data if r["image"]!=name]
        x=np.array([r["features"] for r in train]);mu=x.mean(0);sd=np.maximum(x.std(0),1e-5);z=np.c_[(x-mu)/sd,np.ones(len(x))]
        y=np.array([[r[v]-r[V[0]] for v in V[1:]] for r in train])
        L=np.eye(z.shape[1])*8;L[-1,-1]=.01
        w=np.linalg.solve(z.T@z+L,z.T@y)
        for r in (r for r in data if r["image"]==name):
            pred=np.r_[0,np.r_[(np.array(r["features"])-mu)/sd,1]@w]
            chosen=V[int(np.argmax(pred))]
            folds.append(dict(image=name,preset=r["preset"],chosen=chosen,psnr=r[chosen],regret=max(r[v] for v in V)-r[chosen],gain=r[chosen]-r[V[0]]))
    print("LOIO mean gain vs project3",np.mean([f["gain"] for f in folds]),"mean regret",np.mean([f["regret"] for f in folds]),flush=True)
    (ROOT/"global_loio.json").write_text(json.dumps(folds,indent=2))
    MODEL.write_text(json.dumps(m,separators=(",",":"))+"\n")
if __name__=="__main__":main()
