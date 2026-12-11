import numpy as np
import grid_range as gr
import grid_rans as gs
import grid_entropy as ge
import experiments as exp
from exact_search import ExactSearch

# Compare the actual coded payload sizes for 5 and 20 static contexts.
# Prefer the faster rANS decoder when its stream is within 5% of the adaptive range stream.
def encode_grid(a,b):
    adaptive=np.concatenate((np.array([0],np.uint8),gr.encode_grid(a,b)))
    if a.size<512:return adaptive
    sym,ctx,hist=gs._symbols(a,b,20)
    best=None
    for nctx in (5,20):
        c=ctx//4 if nctx==5 else ctx
        h=hist.reshape(5,4,-1).sum(axis=1) if nctx==5 else hist
        f=gs._normalize(h);cum=gs._cum(f);coded=gs._encode(sym,c,f,cum)
        hdr=np.ascontiguousarray(f[:,:-1],dtype='>u2').view(np.uint8).ravel()
        candidate=np.concatenate((np.array([nctx],np.uint8),hdr,coded))
        if best is None or len(candidate)<len(best):best=candidate
    return best if len(best)<=1.05*len(adaptive) else adaptive

class Hybrid(gs.Rans):
    # Same decoder/stream syntax as version 8; only encoder's mode choice changes.
    @classmethod
    def _write_patch(cls,*args,**kwargs):
        old=ge.encode_grid;ge.encode_grid=encode_grid
        try:return ge.EntropyFast._write_patch.__func__(cls,*args,**kwargs)
        finally:ge.encode_grid=old

class HybridExact(ExactSearch,Hybrid):pass
exp.CLASSES['hybridexact']=HybridExact
for name,cap,depth,fraction,shift,kind in [
 ('hybrid250',250000,200,1.,0.,'C'),('hybrid500fit',500000,128,.65,-.05,'CB'),('hybrid650fit',650000,200,.8,-.05,'CB')]:
    exp.CLASSES[name]=type(name,(Hybrid,),dict(CAP=cap,DEPTH=depth,FRACTION=fraction,QSHIFT=shift,KIND=kind))

if __name__=='__main__':
    rng=np.random.default_rng(42)
    for b in range(1,7):
        for h,w in [(1,1),(3,7),(100,100),(128,512)]:
            for x in [rng.integers(0,1<<b,(h,w),dtype=np.uint16),np.zeros((h,w),np.uint16)]:
                a=encode_grid(x,b);assert np.array_equal(x,gs.decode_grid(a,b,h,w))
    print('48 hybrid mode selection tests passed')
