import dataclasses, math
import numpy as np
import experiments as exp
import pbc3_ops as ops

class FastCache(exp.ErrorCache):
    def propose(self,target,canvas,config,rng,channel,step):
        c=channel; h,w,_=target.shape; scores,ys,xs=self.stats[c]
        k=min(config.top_k,len(scores)); ids=np.argpartition(scores,-k)[-k:]; ids=ids[np.argsort(scores[ids])[::-1]]
        n=max(1,int(config.search_depth)); ids=np.resize(ids,n); ax=xs[ids]; ay=ys[ids]
        mn=max(1,int(config.min_patch_size)); mw=max(mn,min(config.max_patch_size,w)); mh=max(mn,min(config.max_patch_size,h))
        bw=np.clip(np.rint(2**rng.uniform(math.log2(mn),math.log2(mw),n)).astype(np.int64),1,w)
        bh=np.clip(np.rint(2**rng.uniform(math.log2(mn),math.log2(mh),n)).astype(np.int64),1,h)
        xlo=np.maximum(0,ax-bw+1); xhi=np.minimum(ax,w-bw); ylo=np.maximum(0,ay-bh+1); yhi=np.minimum(ay,h-bh)
        x=rng.integers(xlo,xhi+1); y=rng.integers(ylo,yhi+1)
        if self.tables[c] is None:self.tables[c]=exp.integral_fast(self.err[c])
        ia=self.tables[c]; sums=ia[y+bh,x+bw]-ia[y,x+bw]-ia[y+bh,x]+ia[y,x]; area=bw*bh
        keep=sums>0
        if not keep.any():return []
        x,y,bw,bh,sums,area=(a[keep] for a in (x,y,bw,bh,sums,area))
        q=ops.interp(config.search_q_start,config.search_q_end,step,config.patch_count)
        pre=q*ops.norm(sums)-(1-q)*ops.norm(area)
        ids=sorted(ops.select_top_indices(pre,config.proposal_depth),key=lambda i:pre[i],reverse=True)
        return [(c,int(x[i]),int(y[i]),int(bw[i]),int(bh[i])) for i in ids]

class Fast(exp.CLASSES['C']):
    CAP=250000; DEPTH=200; FRACTION=1.; QSHIFT=0.; MASK=None; INIT=None
    @classmethod
    def compress_stream(cls,image,config=None,**kwargs):
        cfg=dataclasses.replace(config,auto_downsample_max_pixels=cls.CAP,search_depth=cls.DEPTH,patch_count=max(1,round(config.patch_count*cls.FRACTION)),learned_filler_q=float(np.clip(config.learned_filler_q+cls.QSHIFT,0,1)))
        if cls.MASK is not None:cfg=dataclasses.replace(cfg,mask_size=cls.MASK)
        if cls.INIT is not None:cfg=dataclasses.replace(cfg,init_search_depth=cls.INIT)
        old=exp.ErrorCache;exp.ErrorCache=FastCache
        try:yield from super().compress_stream(image,cfg,**kwargs)
        finally:exp.ErrorCache=old

for name,cap,depth,fraction,shift,fit,mask,init in [
 ('fast250',250000,200,1,0,False,None,None),
 ('fast500',500000,200,1,0,False,None,None),
 ('fast750',750000,200,0.65,-0.10,False,None,None),
 ('fast1000',1000000,200,0.5,-0.15,False,None,None),
 ('fast500short',500000,128,0.65,-0.05,False,None,None),
 ('fast750short',750000,128,0.4,-0.10,False,None,None),
 ('fast1000short',1000000,128,0.35,-0.15,False,None,None),
 ('fast500fit',500000,128,0.65,-0.05,True,None,None),
 ('fast750fit',750000,128,0.5,-0.10,True,None,None),
 ('fast500mask',500000,128,0.65,-0.05,False,8,None),
 ('fast750mask',750000,128,0.5,-0.10,False,8,None),
]:
    exp.CLASSES[name]=type(name,(Fast,),dict(CAP=cap,DEPTH=depth,FRACTION=fraction,QSHIFT=shift,KIND='CB' if fit else 'C',MASK=mask,INIT=init))

class ScaledInit(exp.DownsampleInitHead):
    def candidates(self,residual,w,h,config):
        pairs=super().candidates(residual,w,h,config)
        q=config.learned_filler_q
        factor=1.6 if q<.5 else 1.25 if q<.7 else 1.
        return [(min(config.max_cell_size,max(1,round(cell*factor))),bits) for cell,bits in pairs]

class FastCoarse(Fast):
    CAP=500000;DEPTH=200;FRACTION=.8
    @classmethod
    def compress_stream(cls,image,config=None,**kwargs):
        old=exp.DownsampleInitHead;exp.DownsampleInitHead=ScaledInit
        try:yield from super().compress_stream(image,config,**kwargs)
        finally:exp.DownsampleInitHead=old

exp.CLASSES['coarse500']=FastCoarse
exp.CLASSES['coarse750']=type('Coarse750',(FastCoarse,),dict(CAP=750000,FRACTION=.6))
