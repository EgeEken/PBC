"""Small encoder-only rank model; actual fitted brush gain/byte teacher."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from macro import base_encode,_base_decode,saliency,_region_candidates,_make_brush,_apply

TRAIN=("ducklings.jpg","field.jpg","monet.jpg","mario64.png","stockpoint.jpg","eiffel.png","sample2.jpg","sample4.jpg")
HIDDEN=16


def features(candidates,remaining,rate):
    arr=[]
    for score,key,mse,mae,bias,grad,hf,spread in candidates:
        c,x,y,x1,y1=key;w=x1-x;h=y1-y
        arr.append([math.log1p(score),math.log(w*h),math.log(w/h),float(c==0),math.log1p(mse),math.log1p(mae),bias/(mae+1),math.log1p(grad),math.log1p(hf),math.log1p(spread),math.log1p(remaining),math.log(rate+1e-8)])
    return np.array(arr,np.float32)


class Policy:
    def __init__(self,path):
        m=np.load(path)
        self.mean=m["mean"];self.std=m["std"];self.w0=m["w0"];self.b0=m["b0"];self.w1=m["w1"];self.b1=m["b1"]
    def __call__(self,candidates,remaining,rate):
        x=(features(candidates,remaining,rate)-self.mean)/self.std
        y=np.maximum(0,x@self.w0+self.b0)@self.w1+self.b1
        # The model learns score calibration; retain a modest analytic prior and
        # candidate history penalty, rather than blindly trusting extrapolation.
        pred=y[:,0]
        prior=np.log1p([c[0] for c in candidates])
        value=.85*pred+.15*prior
        return [candidates[i] for i in np.argsort(value)[::-1]]


def collect(images,seed=17):
    rng=np.random.default_rng(seed);features_all=[];targets=[];names=[]
    for name in TRAIN:
        im=ImageOps.exif_transpose(Image.open(images/name)).convert("RGB")
        src=np.ascontiguousarray(np.array(im.convert("YCbCr")).transpose(2,0,1))
        w,h=im.size
        for bpp in (.012,.09):
            total=max(1200,min(40000,round(bpp*w*h/8)))
            rate=8*total/(w*h)
            base=base_encode(im,total,.45)
            canvas,spent,_=_base_decode(base,w,h)
            remaining=total-spent;hist={}
            for iteration in range(2):
                feat=saliency(src,canvas,max(4,round(max(w,h)/64)))
                candidates=_region_candidates(feat,max(4,round(max(w,h)/64)),w,h,"palette_full",hist)
                if not candidates or remaining<80:break
                ids=list(range(min(4,len(candidates))))
                ids+=list(rng.choice(len(candidates),size=min(5,len(candidates)),replace=False))
                sel=[candidates[i] for i in sorted(set(ids))]
                x=features(sel,remaining,rate)
                budget=min(remaining,max(80,round(remaining*.30)))
                best=None
                for xx,region in zip(x,sel):
                    r=_make_brush(src,canvas,region,budget,rate,"palette_full")
                    if r is None:utility=0.
                    else:
                        rec,gain,delta,cur,shape,feather,_=r
                        c=region[1][0];grad=region[5]
                        utility=gain/max(1,len(rec))*(1.0 if c==0 else .45)*(.8+.4*grad/(grad+8))
                        if best is None or utility>best[0]:best=(utility,region,r)
                    features_all.append(xx);targets.append(math.log1p(utility));names.append(name)
                if best:
                    _,region,r=best
                    rec,gain,delta,cur,shape,feather,_=r
                    _apply(cur,delta,shape,feather,True,cur)
                    remaining-=len(rec);hist[region[1]]=1
        print("train image",name,len(names),flush=True)
    return np.array(features_all),np.array(targets,np.float32)[:,None],np.array(names)


def fit(x,y,seed=17):
    rng=np.random.default_rng(seed)
    mean=x.mean(0);std=np.maximum(x.std(0),.15);x=(x-mean)/std
    w0=rng.normal(0,.15,(x.shape[1],HIDDEN)).astype(np.float32);b0=np.zeros(HIDDEN,np.float32)
    w1=rng.normal(0,.15,(HIDDEN,1)).astype(np.float32);b1=np.mean(y,axis=0)
    pars=[w0,b0,w1,b1];m=[np.zeros_like(p) for p in pars];v=[np.zeros_like(p) for p in pars]
    for step in range(1,801):
        z=x@w0+b0;a=np.maximum(z,0);d=(a@w1+b1-y)*2/len(x)
        dz=(d@w1.T)*(z>0)
        grads=[x.T@dz+.002*w0,dz.sum(0),a.T@d+.002*w1,d.sum(0)]
        for p,g,mm,vv in zip(pars,grads,m,v):
            mm*=.9;mm+=.1*g;vv*=.999;vv+=.001*g*g
            p-=.012*(mm/(1-.9**step))/(np.sqrt(vv/(1-.999**step))+1e-8)
    pred=np.maximum(0,x@w0+b0)@w1+b1
    return dict(mean=mean,std=std,w0=w0,b0=b0,w1=w1,b1=b1),float(np.mean((pred-y)**2)**.5)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--images",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    x,y,n=collect(a.images)
    # Leave-one-image-out check; final weights use only the eight designated training images.
    loo={}
    for name in np.unique(n):
        train=n!=name
        m,_=fit(x[train],y[train])
        pred=np.maximum(0,((x[~train]-m["mean"])/m["std"])@m["w0"]+m["b0"])@m["w1"]+m["b1"]
        loo[name]=float(np.mean((pred-y[~train])**2)**.5)
    m,rmse=fit(x,y)
    np.savez(a.out/"priority.npz",**m)
    np.savez_compressed(a.out/"training_data.npz",features=x,target=y,images=n)
    stats=dict(images=list(TRAIN),examples=len(x),parameters=sum(m[k].size for k in ("w0","b0","w1","b1")),log_utility_train_rmse=rmse,loo_log_utility_rmse=loo)
    (a.out/"training.json").write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)
