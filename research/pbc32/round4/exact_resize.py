import numpy as np
from numba import njit
from PIL import Image
from functools import lru_cache

@lru_cache(maxsize=64)
def weights(n,m):
 c=(np.arange(m,dtype=np.float64)+.5)*(n/m)
 lo=np.maximum(0,(c-2+.5).astype(np.int32));hi=np.minimum(n,(c+2+.5).astype(np.int32))
 pos=lo[:,None]+np.arange(4,dtype=np.int32)[None,:];x=np.abs(pos+.5-c[:,None]);v=np.where(x<1,((1.5*x-2.5)*x)*x+1,np.where(x<2,((-.5*x+2.5)*x-4)*x+2,0.))
 v=np.where(pos<hi[:,None],v,0.);v/=v.sum(axis=1,keepdims=True)
 z=v*(1<<22);coef=np.where(z>=0,z+.5,z-.5).astype(np.int32)
 return np.minimum(pos,n-1),coef

@njit(cache=True)
def horizontal(a,idx,coef):
 h,w,ch=a.shape;m=len(idx);out=np.empty((h,m,ch),np.uint8)
 for y in range(h):
  for x in range(m):
   i0,i1,i2,i3=idx[x];c0,c1,c2,c3=coef[x]
   for c in range(ch):
    z=(np.int32(a[y,i0,c])*c0+np.int32(a[y,i1,c])*c1+np.int32(a[y,i2,c])*c2+np.int32(a[y,i3,c])*c3+np.int32(1<<21))>>22
    out[y,x,c]=min(255,max(0,z))
 return out

@njit(cache=True)
def vertical(a,idx,coef):
 h,w,ch=a.shape;m=len(idx);out=np.empty((m,w*ch),np.uint8);a=a.reshape(h,w*ch)
 for y in range(m):
  i0,i1,i2,i3=idx[y];c0,c1,c2,c3=coef[y]
  for x in range(w*ch):
   z=(np.int32(a[i0,x])*c0+np.int32(a[i1,x])*c1+np.int32(a[i2,x])*c2+np.int32(a[i3,x])*c3+np.int32(1<<21))>>22
   out[y,x]=min(255,max(0,z))
 return out.reshape(m,w,ch)

def resize(im,size):
 w,h=im.size;m,n=size
 if im.size==size:return im
 if m<w or n<h or im.mode not in ('RGB','RGBA'):return im.resize(size,Image.Resampling.BICUBIC)
 # Pillow premultiplies alpha, so preserve its behavior for RGBA.
 if im.mode=='RGBA':return im.resize(size,Image.Resampling.BICUBIC)
 a=np.asarray(im)
 if m!=w:a=horizontal(a,*weights(w,m))
 if n!=h:a=vertical(a,*weights(h,n))
 return Image.fromarray(a)

if __name__=='__main__':
 import time
 rng=np.random.default_rng(42)
 for i in range(100):
  w,h=rng.integers(1,100,2);m,n=w+int(rng.integers(0,200)),h+int(rng.integers(0,200));im=Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8));a=np.asarray(resize(im,(m,n)));b=np.asarray(im.resize((m,n),Image.Resampling.BICUBIC));assert np.array_equal(a,b),(i,w,h,m,n,np.max(abs(a.astype(int)-b)),np.sum(a!=b))
 print('100 exact resize tests passed')
 im=Image.fromarray(rng.integers(0,256,(500,500,3),dtype=np.uint8));size=(4000,3000)
 for fn in (resize,lambda im,size:im.resize(size,Image.Resampling.BICUBIC)):
  for i in range(4):
   t=time.perf_counter();a=fn(im,size);print(fn.__name__,(time.perf_counter()-t)*1000,flush=True)
