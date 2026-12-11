"""Additional isolated follow-ups: B2 coordinate descent, C2 quadtree, E2 bitplanes."""
import numpy as np
from numba import njit
import experiments as exp
import pbc3_ops as ops
from variants import VectorPBC3

@njit(cache=True)
def coordinate_sweep(t,cv,delta,z,indices,pal,ay,ax,ys,ye,xs,xe):
    gh,gw=z.shape
    for gy in range(gh):
        for gx in range(gw):
            corr=norm=0.0
            for y in range(ys[gy],ye[gy]):
                for x in range(xs[gx],xe[gx]):
                    b=ay[y,gy]*ax[x,gx]
                    r=t[y,x]-min(255.0,max(0.0,cv[y,x]+np.rint(delta[y,x])))
                    corr+=b*r;norm+=b*b
            if norm<=0 or corr==0:continue
            v=z[gy,gx];opt=v+corr/norm;idx=int(indices[gy,gx]);cand=idx;dist=abs(opt-v)
            for i in range(len(pal)):
                d=abs(opt-pal[i])
                if d<dist:dist=d;cand=i
            if cand==idx:
                bestdiff=1e9
                for i in range(len(pal)):
                    diff=pal[i]-v
                    if diff*corr>0 and abs(diff)<bestdiff:bestdiff=abs(diff);cand=i
            if cand==idx:continue
            change=pal[cand]-v;sse_gain=0.0
            for y in range(ys[gy],ye[gy]):
                for x in range(xs[gx],xe[gx]):
                    b=ay[y,gy]*ax[x,gx];old=t[y,x]-min(255.0,max(0.0,cv[y,x]+np.rint(delta[y,x])))
                    new=t[y,x]-min(255.0,max(0.0,cv[y,x]+np.rint(delta[y,x]+change*b)))
                    sse_gain+=old*old-new*new
            if sse_gain>0:
                for y in range(ys[gy],ye[gy]):
                    for x in range(xs[gx],xe[gx]):delta[y,x]+=change*ay[y,gy]*ax[x,gx]
                z[gy,gx]=pal[cand];indices[gy,gx]=cand

base_fit=exp.fit_values

def fit_cd(t,cv,p,values,pal):
    h,w=t.shape;gh,gw=values.shape
    if (gh,gw)==(h,w):return p,values
    ay=exp.synthesis_matrix(gh,h);ax=exp.synthesis_matrix(gw,w)
    ys=np.argmax(ay!=0,axis=0);ye=h-np.argmax((ay!=0)[::-1],axis=0)
    xs=np.argmax(ax!=0,axis=0);xe=w-np.argmax((ax!=0)[::-1],axis=0)
    z=values.astype(np.float32);idx=p['indices'].copy();delta=ay@z@ax.T
    for _ in range(2):coordinate_sweep(t,cv,delta,z,idx,pal,ay,ax,ys,ye,xs,xe)
    a=t-np.clip(cv+ops.signed_resample(values,h,w),0,255);v=pal[idx];b=t-np.clip(cv+ops.signed_resample(v,h,w),0,255)
    return (dict(p,indices=idx),v) if np.sum(b*b,dtype=np.float64)<np.sum(a*a,dtype=np.float64) else (p,values)

class B2(exp.CLASSES['B']):
    @classmethod
    def compress_stream(cls,*args,**kwargs):
        old=exp.fit_values;exp.fit_values=fit_cd
        try:yield from super().compress_stream(*args,**kwargs)
        finally:exp.fit_values=old

@njit(cache=True)
def update_tree(tree,offsets,n,bs,err,x0,y0,x1,y1):
    h,w=err.shape
    for by in range(y0,y1):
        for bx in range(x0,x1):
            s=0
            for y in range(by*bs,min(h,(by+1)*bs)):
                for x in range(bx*bs,min(w,(bx+1)*bs)):s+=err[y,x]
            tree[by*n+bx]=s
    for lev in range(1,len(offsets)):
        x0//=2;y0//=2;x1=(x1+1)//2;y1=(y1+1)//2
        prev=n;n//=2;off=offsets[lev-1];dest=offsets[lev]
        for y in range(y0,y1):
            for x in range(x0,x1):
                a=off+2*y*prev+2*x;tree[dest+y*n+x]=tree[a]+tree[a+1]+tree[a+prev]+tree[a+prev+1]

@njit(cache=True)
def tree_sum(tree,offsets,n,bs,err,x0,y0,x1,y1):
    s=0;depth=len(offsets)-1;stack=np.empty((4*len(offsets)+4,3),np.int64);top=1;stack[0,0]=depth;stack[0,1]=0;stack[0,2]=0
    while top:
        top-=1;lev,by,bx=stack[top];span=bs<<lev;x=bx*span;y=by*span
        if x>=x1 or y>=y1 or x+span<=x0 or y+span<=y0:continue
        if x>=x0 and y>=y0 and x+span<=x1 and y+span<=y1:
            s+=tree[offsets[lev]+by*(n>>lev)+bx]
        elif lev==0:
            for yy in range(max(y,y0),min(y+span,y1)):
                for xx in range(max(x,x0),min(x+span,x1)):s+=err[yy,xx]
        else:
            for i in range(4):
                stack[top,0]=lev-1;stack[top,1]=2*by+i//2;stack[top,2]=2*bx+i%2;top+=1
    return s

class HierarchyCache(exp.ErrorCache):
    def __init__(self,target,canvas,bs):
        super().__init__(target,canvas,bs);h,w,_=target.shape
        self.n=1<<(max((h+bs-1)//bs,(w+bs-1)//bs)-1).bit_length();dims=[self.n>>i for i in range(self.n.bit_length())]
        self.offsets=np.cumsum([0]+[d*d for d in dims[:-1]],dtype=np.int64)
        self.trees=[np.zeros(sum(d*d for d in dims),np.int64) for e in self.err]
        for tr,e in zip(self.trees,self.err):update_tree(tr,self.offsets,self.n,bs,e,0,0,(w+bs-1)//bs,(h+bs-1)//bs)
    def update(self,p):
        super().update(p);c,x,y,w,h=(p[k] for k in ('channel','x','y','w','h'));bs=self.bs
        update_tree(self.trees[c],self.offsets,self.n,bs,self.err[c],x//bs,y//bs,(x+w+bs-1)//bs,(y+h+bs-1)//bs)
    def propose(self,target,canvas,config,rng,channel,step):
        c=channel;h,w,_=target.shape;scores,ys,xs=self.stats[c]
        k=min(config.top_k,len(scores));ids=np.argpartition(scores,-k)[-k:];ids=ids[np.argsort(scores[ids])[::-1]]
        anchors=[(c,int(ys[i]),int(xs[i])) for i in ids];specs=[];sums=[];areas=[]
        for i in range(max(1,int(config.search_depth))):
            _,x,y,bw,bh,_,_=ops.sample_box(rng,anchors[i%len(anchors)],w,h,config)
            s=tree_sum(self.trees[c],self.offsets,self.n,self.bs,self.err[c],x,y,x+bw,y+bh)
            if s<=0:continue
            specs.append((c,x,y,bw,bh));sums.append(float(s));areas.append(float(bw*bh))
        if not specs:return []
        q=ops.interp(config.search_q_start,config.search_q_end,step,config.patch_count);pre=q*ops.norm(sums)-(1-q)*ops.norm(areas)
        keep=sorted(ops.select_top_indices(pre,config.proposal_depth),key=lambda i:pre[i],reverse=True)
        return [specs[i] for i in keep]

class C2(exp.CLASSES['C']):
    @classmethod
    def compress_stream(cls,*args,**kwargs):
        old=exp.ErrorCache;exp.ErrorCache=HierarchyCache
        try:yield from super().compress_stream(*args,**kwargs)
        finally:exp.ErrorCache=old

class E2(VectorPBC3):
    VERSION=4
    @classmethod
    def _write_grid(cls,bw,flat,bitcount):
        vals=np.ascontiguousarray(flat,dtype='>u2');bits=np.unpackbits(vals.view(np.uint8)).reshape(-1,16)[:,16-bitcount:].T.ravel()
        if bw.nbits:
            prefix=(bw.acc>>np.arange(bw.nbits-1,-1,-1))&1;bits=np.concatenate((prefix.astype(np.uint8),bits))
        full=bits.size//8*8;bw.data.extend(np.packbits(bits[:full]).tobytes());bw.nbits=bits.size-full
        bw.acc=int(np.packbits(bits[full:])[0])>>(8-bw.nbits) if bw.nbits else 0
    @classmethod
    def _read_grid(cls,br,n,bitcount):
        bits=VectorPBC3._read_grid(br,n*bitcount,1).reshape(bitcount,n).T
        return bits@(1<<np.arange(bitcount-1,-1,-1,dtype=np.uint16))

class G_fixed(VectorPBC3):
    @classmethod
    def compress_stream(cls,image,config=None,**kwargs):
        import dataclasses
        return super().compress_stream(image,dataclasses.replace(config,auto_downsample_max_pixels=1_000_000),**kwargs)

exp.CLASSES.update(B2=B2,C2=C2,E2=E2,G_fixed=G_fixed)

class D2(VectorPBC3):
    @classmethod
    def compress_stream(cls,image,config=None,**kwargs):
        import dataclasses
        from pathlib import Path
        path=str(Path(__file__).with_name('entropy_policy.npz').resolve())
        return super().compress_stream(image,dataclasses.replace(config,learned_filler_model_path=path),**kwargs)
exp.CLASSES['D2']=D2

import dataclasses
for cap in (125_000,500_000,1_000_000):
    def fixed(cls,image,config=None,*,_cap=cap,**kwargs):
        return exp.CLASSES['C'].compress_stream(image,dataclasses.replace(config,auto_downsample_max_pixels=_cap),**kwargs)
    name=f'C{cap//1000}k'
    exp.CLASSES[name]=type(name,(exp.CLASSES['C'],),{'compress_stream':classmethod(fixed)})
