"""Distill the entropy-aware top-3 teacher into the released MLP's frozen-feature action head.
Training and validation sources are packaged scikit-image sample images, not HPT.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
from PIL import Image
import skimage
import experiments as exp
import learned_filler as lf
import pbc3_ops as ops
from pbc3_types import PBC3Config

TRAIN=['astronaut.png','brick.png','camera.png','coffee.png','coins.png','grass.png','gravel.png','horse.png','ihc.png','moon.png','motorcycle_left.png','page.png','rocket.jpg','text.png']
VAL=['chelsea.png','hubble_deep_field.jpg','retina.jpg']
PRESETS=['compression','balanced','quality','high_quality']

def collect(names,folder,policy):
    X=[];Y=[];groups=[];current=''
    def teacher(model,target,canvas,cfg,rng,cb,step,c,entropy):
        h,w,ch=target.shape;boxes=lf.propose_boxes(target,canvas,cfg,rng,c,step)[:max(1,model.candidates)]
        if not boxes:return None,None
        q=model.q_override if model.q_override>=0 else ops.interp(cfg.q_start,cfg.q_end,step,cfg.patch_count)
        feats=model._featurize(target,canvas,boxes,step,q,w,h,cfg.patch_count,ch).astype(np.float32)
        f=(feats-model.feat_mean)/model.feat_std
        logits,v=model._forward(f);lam=lf.lambda_for_q(q,model.lmin,model.lmax);best=None;score=-np.inf;label=None;features=None
        for j in v[:,0].argsort()[::-1][:max(1,model.top_k)]:
            for a in np.argsort(logits[j])[::-1][:3]:
                p,z,d,b=lf.build_action(target,canvas,boxes[j],cfg,cb,int(a))
                if d<=0:continue
                s=d-lam*exp.rate_proxy(p,cb)
                if s>score:best=(p,z);score=s;label=a;features=f[j].copy()
        if best is not None:X.append(features);Y.append(label);groups.append(current)
        return best if best is not None else (None,None)
    old=exp.select_rerank;exp.select_rerank=teacher
    try:
        for current in names:
            with Image.open(folder/current) as im:
                im=im.convert('RGB')
                for preset in PRESETS:
                    cfg=getattr(PBC3Config,preset)(learned_filler_model_path=str(policy),compute_final_mse=False)
                    exp.CLASSES['D'].compress(im,cfg)
            print('teacher',current,len(Y),flush=True)
    finally:exp.select_rerank=old
    return np.asarray(X,np.float32),np.asarray(Y,np.int64),np.asarray(groups)

def softmax(x):
    a=np.exp(x-x.max(axis=1,keepdims=True));return a/a.sum(axis=1,keepdims=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='entropy_policy.npz');p.add_argument('--stats',default='entropy_training.json');a=p.parse_args()
    root=Path(skimage.__file__).parent/'data';policy=Path('patch_policy.npz').resolve();t=time.perf_counter()
    X,y,g=collect(TRAIN,root,policy);V,vy,vg=collect(VAL,root,policy)
    with np.load(policy) as z:weights={k:z[k] for k in z.files}
    def hidden(x):return lf._silu(lf._silu(x@weights['W0'].T+weights['b0'])@weights['W2'].T+weights['b2'])
    H=hidden(X);VH=hidden(V);W0=weights['Wa'].copy();b0=weights['ba'].copy();W=W0.copy();b=b0.copy()
    oldp=softmax(H@W0.T+b0);orig_train=float(np.mean((H@W0.T+b0).argmax(1)==y));orig_val=float(np.mean((VH@W0.T+b0).argmax(1)==vy))
    def eval_loss(W,b):
        probs=softmax(VH@W.T+b);return float(-np.log(np.maximum(1e-12,probs[np.arange(len(vy)),vy])).mean()),float(np.mean(probs.argmax(1)==vy))
    rng=np.random.default_rng(2003);mW=np.zeros_like(W);vW=np.zeros_like(W);mb=np.zeros_like(b);vb=np.zeros_like(b);step=0;best=(eval_loss(W,b)[0],W.copy(),b.copy(),0);trace=[]
    for epoch in range(25):
        for idx in np.array_split(rng.permutation(len(y)),max(1,math.ceil(len(y)/64))):
            h=H[idx];p=softmax(h@W.T+b);target=oldp[idx]*0.2;target[np.arange(len(idx)),y[idx]]+=0.8;d=(p-target)/len(idx)
            gw=d.T@h+0.001*(W-W0);gb=d.sum(0)+0.001*(b-b0);step+=1
            mW=.9*mW+.1*gw;vW=.999*vW+.001*gw**2;mb=.9*mb+.1*gb;vb=.999*vb+.001*gb**2
            lr=0.0003;W-=lr*(mW/(1-.9**step))/(np.sqrt(vW/(1-.999**step))+1e-8);b-=lr*(mb/(1-.9**step))/(np.sqrt(vb/(1-.999**step))+1e-8)
        loss,acc=eval_loss(W,b);trace.append([epoch+1,loss,acc])
        if loss<best[0]:best=(loss,W.copy(),b.copy(),epoch+1)
    _,W,b,epoch=best;weights['Wa']=W;weights['ba']=b
    np.savez(a.out,**weights)
    stats={'train_images':TRAIN,'validation_images':VAL,'train_samples':len(y),'validation_samples':len(vy),'original_train_accuracy':orig_train,'original_validation_accuracy':orig_val,'distilled_train_accuracy':float(np.mean((H@W.T+b).argmax(1)==y)),'distilled_validation_accuracy':eval_loss(W,b)[1],'best_epoch':epoch,'validation_trace':trace,'elapsed_seconds':time.perf_counter()-t,'policy_out':a.out}
    Path(a.stats).write_text(json.dumps(stats,indent=2));print(json.dumps({k:v for k,v in stats.items() if k!='validation_trace'}),flush=True)
if __name__=='__main__':main()
