"""Small-data ridge models. Teacher fits alternatives only offline."""
import json,math,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from pbc4_experimental import registry,refine,macro,warped
from PBC3 import PBC3,preload_numba
from pbc3_types import PBC3Config
from pilot import metric

TRAIN=("ducklings.jpg","field.jpg","monet.jpg","mario64.png","stockpoint.jpg","eiffel.png","sample2.jpg","sample4.jpg")
ROOT=Path("refine4")
DATA=Path("data")
MODEL=Path("hf_exp/pbc4_experimental/refine_model.json")

def baseline(rgb,preset):
    cfg=getattr(PBC3Config,preset)(compute_final_mse=False,learned_filler_model_path=str(Path("hf_exp/patch_policy.npz").resolve()))
    return PBC3.compress(Image.fromarray(rgb),cfg).data

def ridge(rows,key,reg=4):
    x=np.array([r["features"] for r in rows]);y=np.array([r["target"] for r in rows])
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-5);z=np.c_[(x-mu)/sd,np.ones(len(x))]
    L=np.eye(z.shape[1])*reg;L[-1,-1]=.01
    w=np.linalg.solve(z.T@z+L,z.T@y)
    # Whole-image leave-out, never randomly split overlapping brushes.
    fold=[]
    for name in sorted(set(r["image"] for r in rows)):
        train=np.array([r["image"]!=name for r in rows])
        xx=x[train];mm=xx.mean(0);ss=np.maximum(xx.std(0),1e-5)
        zz=np.c_[(xx-mm)/ss,np.ones(len(xx))]
        ww=np.linalg.solve(zz.T@zz+L,zz.T@y[train])
        pred=np.c_[(x[~train]-mm)/ss,np.ones((~train).sum())]@ww
        e=y[~train]
        fold.append(dict(image=name,points=len(e),correct=int(np.sum((pred>0)==(e>0))),regret=float(np.mean(np.where((pred>0)!=(e>0),abs(e),0)))))
    print(key,"examples",len(x),"LOIO direction accuracy",sum(r["correct"] for r in fold)/len(x),"regret",sum(r["regret"]*r["points"] for r in fold)/len(x),flush=True)
    return dict(mean=mu.tolist(),std=sd.tolist(),weights=w.tolist(),loio=fold)

def main():
    brush_rows=[];base_rows=[]
    preload_numba()
    for name in TRAIN:
        rgb=np.array(ImageOps.exif_transpose(Image.open(DATA/name)).convert("RGB"))
        src=np.ascontiguousarray(np.array(Image.fromarray(rgb).convert("YCbCr")).transpose(2,0,1))
        _,h,w=src.shape;cell=max(4,round(max(w,h)/64))
        sizes=[len(baseline(rgb,p)) for p in ("compression","high_quality")]
        for n in sizes:
            rate=n*8/(w*h);fraction=registry.decide(rgb,n)
            streams=[refine.encode(rgb,n,v,fraction) for v in ("project3","warp_project3")]
            ps=[metric(rgb,refine.decode(s))[0] for s in streams]
            base_rows.append(dict(image=name,bytes=n,features=refine.base_features(src,rate).tolist(),target=ps[1]-ps[0],uniform=ps[0],warped=ps[1]))
            # Train on regions from both coarse canvases. Fit the teacher alternatives
            # to the same canvas and cap, then simulate one selected update.
            for use_warp in (False,True):
                base=warped.encode(src,n,fraction,refine.WARP_MAGIC) if use_warp else macro.base_encode(Image.fromarray(rgb),n,fraction)
                canvas,spent,_=warped.decode(base,w,h) if use_warp else macro._base_decode(base,w,h,True)
                hist={}
                for step in range(3):
                    feat=macro.saliency(src,canvas,cell)
                    candidates=macro._region_candidates(feat,cell,w,h,"fovea_full",hist)
                    if not candidates or n-spent<100:break
                    remaining=n-spent
                    cap=min(remaining,max(80,round(remaining*.30)))
                    region=candidates[0];_,key,*_=region
                    c,x,y,x1,y1=key
                    cur=canvas[c,y:y1,x:x1];prev=cur.copy()
                    features=refine.brush_features(src,canvas,region,cap,rate)
                    fits=[]
                    for v in ("project3","ink"):
                        result=refine.fit(src,canvas,region,cap,rate,v)
                        fits.append((v,result,cur.copy() if result else None))
                        cur[:]=prev
                    scores=[(r[1][1]/len(r[1][0]) if r[1] else 0.) for r in fits]
                    if not max(scores):break
                    brush_rows.append(dict(image=name,bytes=n,warp=use_warp,features=features.tolist(),target=math.log((scores[1]+1)/(scores[0]+1)),project=scores[0],ink=scores[1]))
                    selected=fits[int(scores[1]>scores[0])]
                    cur[:]=selected[2];spent+=len(selected[1][0]);hist[key]=hist.get(key,0)+1
            (ROOT/"training_rows.json").write_text(json.dumps(dict(brush=brush_rows,base=base_rows),indent=2))
            print(name,n,"uniform/warp",*(round(x,3) for x in ps),"teacher brushes",len(brush_rows),flush=True)
    m={"brush":ridge(brush_rows,"brush"),"base":ridge(base_rows,"base",reg=8)}
    MODEL.write_text(json.dumps(m,separators=(",",":"))+"\n")

if __name__=="__main__":main()
