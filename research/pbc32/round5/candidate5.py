import dataclasses
import numpy as np
from numba import njit
from final4 import ZeroExact
from pbc3_types import BitWriter
import pbc3_ops as ops
import learned_filler as lf
from grid_entropy import rank_order

def patch_rate(p, cb=2):
    bw=BitWriter(); ZeroExact._write_patch(bw,p,cb)
    return len(bw.data)*8+bw.nbits

def palette(p,bias=True):
    return ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],bias)

def loss(t,cv):
    d=t-np.clip(cv,0,255)
    return float(np.sum(d*d,dtype=np.int64))

@njit(cache=True)
def symbol_entropy(a,k):
    h,w=a.shape;freq=np.zeros((5,k),np.int64)
    for y in range(h):
        for x in range(w):
            l=int(a[y,x-1]) if x else 0;u=int(a[y-1,x]) if y else 0;ul=int(a[y-1,x-1]) if y and x else 0
            p=min(l,u) if ul>=max(l,u) else max(l,u) if ul<=min(l,u) else l+u-ul
            c=min(4,abs(l-u)+abs(l-ul)+abs(u-ul));s=(int(a[y,x])-p)&(k-1);freq[c,s]+=1
    cost=0.
    for c in range(5):
        total=freq[c].sum()
        for s in range(k):
            n=freq[c,s]
            if n:cost+=n*np.log2(total/n)
    return cost

def quick_rate(p):
    pal=palette(p);_,inv=rank_order(pal);a=np.ascontiguousarray(inv[p['indices']]);b=p['bitcount'];n=a.size
    return 125+min(n*b,symbol_entropy(a,1<<b)*1.12+min(1<<b,n)*5+32)

def fast_brush2(c,x,y,w,h,t,v,cfg,lam,cells=(1,2,3,4,6,8,12,16),bits=(2,3,4,5,6),shortlist=3):
    r=t-v;best=None;bd=0;score=loss(t,v);cand=[]
    # Approximate synthesis error once per grid resolution; quantization loss at the grid resolution.
    for cs in cells:
        small=ops.signed_resample_cells(r,cs);neg,pos=ops.palette_bounds(small);mask=ops.mask_from_values(small,cfg.mask_size,neg,pos,cfg.positive_bias)
        base=loss(t,v+ops.signed_resample(small,h,w));scale=h*w/small.size
        a=np.clip(small,-neg,pos).astype(np.int32)
        for b in bits:
            pal=ops.palette_generator(mask,b,neg,pos,cfg.positive_bias);bc=ops.resolve_palette_bitcount(mask,b,neg,pos,cfg.positive_bias)
            lut=ops.quantize_signed(np.arange(-neg,pos+1,dtype=np.int16),pal);idx=lut[a+neg];z=pal[idx]
            p=dict(channel=c,x=x,y=y,w=w,h=h,cell_size=cs,indices=idx,palette_mode=0,palette=None,bitcount=bc,mask=mask,neg=neg,pos=pos,max_bitcount=b)
            err=small.astype(np.int32)-z;proxy=base+scale*np.sum(err*err,dtype=np.int64)+lam*quick_rate(p)
            cand.append((proxy,p,z))
    for _,p,z in sorted(cand,key=lambda a:a[0])[:shortlist]:
        d=ops.signed_resample(z,h,w).astype(np.int32);s=loss(t,v+d)
        if s>=score:continue
        s+=lam*patch_rate(p)
        if s<score:score=s;best=p;bd=d
    return best,bd

class RateInit:
    MULT=1.
    def select(self,c,target,canvas,w,h,config,cb):
        q=config.learned_filler_q;lam=lf.lambda_for_q(q,2.955,3407.)*self.MULT/(1.,1.10,.83,1.)[c]
        v=canvas[:,:,c];t=target[:,:,c]
        p,d=fast_brush2(c,0,0,w,h,t,v,config,lam,cells=(2,4,6,8,12,16,24),bits=(3,4,5,6),shortlist=2)
        if p is None:p,z=ops.make_patch(c,0,0,w,h,24,t-v,config,2)
        else:z=palette(p,config.positive_bias)[p['indices']]
        return p,z,p['cell_size'],p['bitcount']

class LearnedProxyShort3(ZeroExact):
    FRACTION=.2; MULT=3.
    @classmethod
    def compress_stream(cls,image,config=None,**kwargs):
        import experiments as exp
        old=exp.DownsampleInitHead;exp.DownsampleInitHead=type('Init',(RateInit,),dict(MULT=cls.MULT))
        cfg=dataclasses.replace(config,patch_count=max(1,round(config.patch_count*cls.FRACTION)))
        try:yield from super().compress_stream(image,cfg,**kwargs)
        finally:exp.DownsampleInitHead=old

