import math, dataclasses
import numpy as np
from numba import njit
import pbc3_ops as ops
import experiments as exp
from native_bits import NativeRange, NativeHybrid
from fast_features import Fused
from grid_range import Range
from grid_hybrid import Hybrid
from native_bits import NativeBits
import static_model as sm

@njit(cache=True)
def quant(a,pal,nearest,lam,mode):
 h,w=a.shape;k=len(pal);out=np.empty((h,w),np.uint16)
 # Context counts trained on the original quantized patch, encoder-only.
 hist=np.zeros((20,k),np.int64);globalh=np.zeros(k,np.int64)
 for y in range(h):
  for x in range(w):
   l=int(nearest[y,x-1]) if x else 0;u=int(nearest[y-1,x]) if y else 0;ul=int(nearest[y-1,x-1]) if x and y else 0
   p,c=sm.context(l,u,ul,k,0);d=(int(nearest[y,x])-p)&(k-1);s=2*d if d<(k+1)//2 else 2*(k-d)-1
   hist[c,s]+=1;globalh[s]+=1
 rate=np.empty((20,k),np.float64)
 for c in range(20):
  for s in range(k):
   prob=(hist[c,s]+12*(globalh[s]+1)/(h*w+k))/(hist[c].sum()+12)
   rate[c,s]=-math.log2(prob)
 z=np.argmin(np.abs(pal.astype(np.int32)))
 for y in range(h):
  for x in range(w):
   l=int(out[y,x-1]) if x else 0;u=int(out[y-1,x]) if y else 0;ul=int(out[y-1,x-1]) if x and y else 0
   p,c=sm.context(l,u,ul,k,0);v=int(a[y,x]);n=np.int64(nearest[y,x]);best=n;cost=1e30
   # Search all ranks for low bitcounts; nearest/predictor/zero and neighbors for larger grids.
   candidates=(n,p,z,l,u,max(0,n-1),min(k-1,n+1))
   for s0 in candidates:
    d=(s0-p)&(k-1);s=2*d if d<(k+1)//2 else 2*(k-d)-1
    diff=v-int(pal[s0]);loss=diff*diff+lam*rate[c,s]
    if loss<cost:cost=loss;best=s0
   out[y,x]=best
 return out

def make_wrapper(orig,lam,mode):
 def make(c,x,y,w,h,cs,residual,config,mb):
  p,vals=orig(c,x,y,w,h,cs,residual,config,mb)
  if p['indices'].size<64:return p,vals
  pal=ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],config.positive_bias)
  order=np.argsort(pal,kind='stable');inv=np.empty(len(order),np.uint16);inv[order]=np.arange(len(order),dtype=np.uint16)
  nearest=np.ascontiguousarray(inv[p['indices']]);small=ops.signed_resample_cells(residual,cs)
  z=quant(small,pal[order],nearest,lam/max(1,cs**2),mode)
  idx=order[z].astype(np.uint16);p=dict(p,indices=idx);return p,pal[idx]
 return make

class QuantMixin:
 LAM=24.; MODE=0; SCALE_Q=True
 @classmethod
 def compress_stream(cls,image,config=None,**kwargs):
  old=ops.make_patch
  q=config.learned_filler_q
  lam=cls.LAM*(1.15-q)**2/.55**2 if cls.SCALE_Q else cls.LAM
  ops.make_patch=make_wrapper(old,lam,cls.MODE)
  try:yield from super().compress_stream(image,config,**kwargs)
  finally:ops.make_patch=old

class ExactQuant(QuantMixin,NativeRange):pass
class FastQuant(QuantMixin,NativeBits,Hybrid):pass
for lam in (8,24,64,160):
 exp.CLASSES[f'quant{lam}']=type(f'quant{lam}',(ExactQuant,),dict(LAM=lam))
for cap,fraction,shift in [(500000,.65,-.05),(750000,.5,-.05),(1000000,.4,-.05),(1000000,.3,-.12),(1500000,.3,-.12)]:
 for lam in (24,80):
  name=f'q{cap//1000}_{int(fraction*100)}_{int(-shift*100)}_{lam}'
  exp.CLASSES[name]=type(name,(FastQuant,),dict(CAP=cap,FRACTION=fraction,QSHIFT=shift,LAM=lam,DEPTH=96,KIND='C'))
