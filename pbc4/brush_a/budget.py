"""Small-data global base/paint allocation: ridge over source fundamentals."""
import argparse,math,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image,ImageOps
from macro import encode,decode,saliency
from train import TRAIN

FRACTIONS=np.array([.45,.65,.85])


def features(rgb,target):
    h,w=rgb.shape[:2]
    ycc=np.ascontiguousarray(np.array(Image.fromarray(rgb).convert("YCbCr")).transpose(2,0,1))
    f=saliency(ycc,ycc,max(4,round(max(w,h)/64)))
    g=f[0,:,:,3];hf=f[0,:,:,4]
    # Concentration of sharpness, sharp edge vs high-frequency texture,
    # image scale and budget. No category labels, no semantic embedding.
    gmean=float(g.mean());hfmean=float(hf.mean())
    hi=np.percentile(g,90)
    concentrated=float(np.sum(g[g>=hi])/(g.sum()+1e-8))
    return np.array([math.log(8*target/(w*h)+1e-8),math.log(w*h/1e6),math.log1p(gmean),math.log1p(hfmean),concentrated,float((g>8).mean()),math.log1p(float(g.std()))],np.float64)


def collect(job):
    name,root=job
    src=np.array(ImageOps.exif_transpose(Image.open(root/name)).convert("RGB"))
    h,w=src.shape[:2];rows=[]
    for bpp in (.004,.025,.12):
        target=max(1200,min(70000,round(bpp*w*h/8)))
        xx=features(src,target)
        mse=[]
        for f in FRACTIONS:
            b=encode(src,target,"fovea_full",float(f));r=decode(b)
            me=0.
            for j in range(0,h,128):
                d=r[j:j+128].astype(np.float32)-src[j:j+128]
                me+=np.sum(d*d,dtype=np.float64)
            mse.append(float(me/src.size))
        rows.append((xx,np.log(mse)-np.log(mse[0]),name,target))
        print("budget teacher",name,target,[round(x,3) for x in mse],flush=True)
    return rows


def fit(x,y):
    mean=x.mean(0);std=np.maximum(x.std(0),.15)
    xx=np.c_[(x-mean)/std,np.ones(len(x))]
    w=np.linalg.solve(xx.T@xx+np.eye(xx.shape[1])*5,xx.T@y)
    return mean,std,w


def decide(rgb,target,model):
    xx=features(rgb,target)
    v=np.r_[(xx-model["mean"])/model["std"],1]@model["weights"]
    return float(FRACTIONS[int(np.argmin(v))])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--images",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=sum(list(pool.map(collect,[(n,a.images) for n in TRAIN])),[])
    x=np.array([r[0] for r in rows]);y=np.array([r[1] for r in rows]);n=np.array([r[2] for r in rows])
    loo=[]
    for name in TRAIN:
        train=n!=name;mean,std,w=fit(x[train],y[train])
        pred=np.c_[(x[~train]-mean)/std,np.ones((~train).sum())]@w
        yy=y[~train]
        for j,k in enumerate(pred.argmin(1)):
            loo.append(dict(image=name,choice=float(FRACTIONS[k]),oracle=float(FRACTIONS[yy[j].argmin()]),regret_db=float(10/math.log(10)*(yy[j,k]-yy[j].min())),vs_fixed_db=float(-10/math.log(10)*yy[j,k])))
    mean,std,w=fit(x,y)
    np.savez(a.out/"budget.npz",mean=mean,std=std,weights=w)
    np.savez_compressed(a.out/"budget_training.npz",features=x,target=y,images=n)
    stats=dict(images=list(TRAIN),examples=len(rows),actual_encodes=len(rows)*len(FRACTIONS),parameters=int(w.size),loo=loo,mean_loo_regret_db=float(np.mean([r["regret_db"] for r in loo])),mean_loo_vs_fixed_db=float(np.mean([r["vs_fixed_db"] for r in loo])))
    (a.out/"budget.json").write_text(json.dumps(stats,indent=2));print(stats,flush=True)
