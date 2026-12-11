import numpy as np
from numba import njit
import experiments as exp
import pbc3_ops as ops
from native_bits import NativeRange, NativeBits
from fast_output import FastOutput,ExactOutput
from rd_quant import quant,QuantMixin
from grid_range import encode_grid,decode_grid
from grid_hybrid import Hybrid
from profile4 import Profile

@njit(cache=True)
def centroids(a,idx,pal):
 k=len(pal);counts=np.zeros(k,np.int64);sums=np.zeros(k,np.int64)
 for i in range(a.shape[0]):
  for j in range(a.shape[1]):
   t=idx[i,j];counts[t]+=1;sums[t]+=int(a[i,j])
 out=pal.copy()
 for i in range(k):
  if counts[i]:out[i]=min(255,max(-255,int(np.rint(sums[i]/counts[i]))))
 # Preserve rank order without increasing the squared-error objective via weighted pooling.
 for i in range(1,k):
  if out[i]<out[i-1]:
   lo=i-1;hi=i;cnt=counts[lo]+counts[hi];s=sums[lo]+sums[hi]
   v=int(np.rint(s/max(1,cnt))) if cnt else int(out[lo]);v=min(255,max(-255,v))
   while lo>0 and v<out[lo-1]:
    lo-=1;cnt+=counts[lo];s+=sums[lo];v=min(255,max(-255,int(np.rint(s/max(1,cnt)))))
   out[lo:hi+1]=v
 return out

def make_wrapper(orig,lam,refine):
 def make(c,x,y,w,h,cs,residual,config,mb):
  p,vals=orig(c,x,y,w,h,cs,residual,config,mb)
  if p['indices'].size<64:return p,vals
  pal=ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],config.positive_bias)
  order=np.argsort(pal,kind='stable');inv=np.empty(len(order),np.uint16);inv[order]=np.arange(len(order),dtype=np.uint16)
  near=np.ascontiguousarray(inv[p['indices']]);small=ops.signed_resample_cells(residual,cs);spal=pal[order]
  z=quant(small,spal,near,lam/max(1,cs**2),0)
  if cs==1 and p['indices'].size>=1024 and len(pal)<=32:
   new=centroids(small,z,spal)
   if refine:
    z=quant(small,new,z,lam,0);new=centroids(small,z,new)
   oldloss=np.sum((small.astype(np.int32)-spal[z])**2,dtype=np.int64);newloss=np.sum((small.astype(np.int32)-new[z])**2,dtype=np.int64)
   if oldloss-newloss>max(1.,lam)*len(new)*4:
    p=dict(p,indices=z,palette=new,palette_mode=1);return p,new[z]
  idx=order[z].astype(np.uint16);p=dict(p,indices=idx);return p,pal[idx]
 return make

class PaletteRange(NativeRange):
 VERSION=11
 @classmethod
 def _write_patch(cls,bw,p,cb):
  if p.get('palette_mode')!=1:return super()._write_patch(bw,p,cb)
  bw.write(p['channel'],cb)
  for k in ('x','y','w','h'):bw.write(p[k],16)
  bw.write(1,1);b=p['bitcount'];bw.write(b,4)
  for v in p['palette']:bw.write(int(v)+255,9)
  bw.write(p['cell_size'],16);idx=p['indices'];coded=encode_grid(np.ascontiguousarray(idx),b)
  use=len(coded)*8+24<idx.size*b;bw.write(int(use),1)
  if use:bw.write(len(coded),24);cls._write_grid(bw,coded,8)
  else:cls._write_grid(bw,idx.ravel(),b)
 @classmethod
 def _read_patch(cls,br,cb,positive_bias=True):
  # Read mode and common fields directly to handle both generated and explicit palettes.
  c=br.read(cb);x,y,w,h=[br.read(16) for _ in range(4)];mode=br.read(1)
  if mode:
   b=br.read(4);pal=np.array([br.read(9)-255 for _ in range(1<<b)],dtype=np.int16);order=np.arange(len(pal),dtype=np.uint16)
  else:
   mask=[br.read(1) for _ in range(br.read(10))];neg,pos,mb=br.read(8),br.read(8),br.read(4)
   b=ops.resolve_palette_bitcount(mask,mb,neg,pos,positive_bias);pal=ops.palette_generator(mask,mb,neg,pos,positive_bias)
   order=np.argsort(ops.palette_generator(mask,mb,neg,pos,True),kind='stable')
  cs=br.read(16);gh,gw=ops.ceil_div(h,cs),ops.ceil_div(w,cs)
  if br.read(1):
   n=br.read(24);a=cls._read_grid(br,n,8).astype(np.uint8);idx=order[decode_grid(a,b,gh,gw)]
  else:idx=cls._read_grid(br,gh*gw,b).reshape(gh,gw)
  return c,x,y,w,h,cs,pal[idx],b

class CentroidMixin:
 LAM=64.;REFINE=False;SHIFT=0.
 @classmethod
 def compress_stream(cls,image,config=None,**kwargs):
  import dataclasses
  cfg=dataclasses.replace(config,learned_filler_q=float(np.clip(config.learned_filler_q+cls.SHIFT,0,1)))
  q=config.learned_filler_q;lam=cls.LAM*(1.15-q)**2/.55**2
  old=ops.make_patch;ops.make_patch=make_wrapper(old,lam,cls.REFINE)
  try:yield from super().compress_stream(image,cfg,**kwargs)
  finally:ops.make_patch=old

class CentroidCV(CentroidMixin,FastOutput,PaletteRange):VERSION=12
class CentroidEX(CentroidMixin,ExactOutput,PaletteRange):VERSION=11
for lam,shift,refine in [(64,0,False),(96,.03,False),(160,.05,False),(96,.03,True)]:
 name=f'cent{lam}_{int(shift*100)}_{int(refine)}';exp.CLASSES[name]=type(name,(CentroidCV,),dict(LAM=lam,SHIFT=shift,REFINE=refine))
