"""Pixel-equivalent optimized synthesis, independent of encoder models."""
from functools import lru_cache
import numpy as np
from numba import njit
from PIL import Image

# Adapted from the already-tested PBC3.1 Pillow-equivalent cubic resizer.
@lru_cache(maxsize=64)
def weights(n,m):
    c=(np.arange(m,dtype=np.float64)+.5)*(n/m)
    lo=np.maximum(0,(c-2+.5).astype(np.int32));hi=np.minimum(n,(c+2+.5).astype(np.int32))
    pos=lo[:,None]+np.arange(4,dtype=np.int32)[None,:]
    x=np.abs(pos+.5-c[:,None])
    v=np.where(x<1,((1.5*x-2.5)*x)*x+1,np.where(x<2,((-.5*x+2.5)*x-4)*x+2,0.))
    v=np.where(pos<hi[:,None],v,0.);v/=v.sum(axis=1,keepdims=True)
    z=v*(1<<22)
    coef=np.where(z>=0,z+.5,z-.5).astype(np.int32)
    return np.minimum(pos,n-1),coef


@njit(cache=True)
def horizontal(a,idx,coef):
    h,w=a.shape;m=len(idx);out=np.empty((h,m),np.uint8)
    for y in range(h):
        for x in range(m):
            i0,i1,i2,i3=idx[x];c0,c1,c2,c3=coef[x]
            v=(np.int32(a[y,i0])*c0+np.int32(a[y,i1])*c1+np.int32(a[y,i2])*c2+np.int32(a[y,i3])*c3+(1<<21))>>22
            out[y,x]=min(255,max(0,v))
    return out


@njit(cache=True)
def vertical(a,idx,coef,out):
    h,w=a.shape;m=len(idx)
    for y in range(m):
        i0,i1,i2,i3=idx[y];c0,c1,c2,c3=coef[y]
        for x in range(w):
            v=(np.int32(a[i0,x])*c0+np.int32(a[i1,x])*c1+np.int32(a[i2,x])*c2+np.int32(a[i3,x])*c3+(1<<21))>>22
            out[y,x]=min(255,max(0,v))


def resize_into(a,out):
    h,w=a.shape;oh,ow=out.shape
    if w!=ow:a=horizontal(a,*weights(w,ow))
    if h!=oh:vertical(a,*weights(h,oh),out)
    else:out[:]=a


@lru_cache(maxsize=1)
def color_tables():
    # Build exactly the installed Pillow's component lookup tables, not a
    # different YCbCr conversion with rounding discrepancies.
    cb,cr=np.meshgrid(np.arange(256,dtype=np.uint8),np.arange(256,dtype=np.uint8),indexing="ij")
    lo=np.array(Image.fromarray(np.stack((np.zeros_like(cb),cb,cr),-1),mode="YCbCr").convert("RGB"),np.int16)
    hi=np.array(Image.fromarray(np.stack((np.full_like(cb,255),cb,cr),-1),mode="YCbCr").convert("RGB"),np.int16)
    d=np.where(lo>0,lo,hi-255).astype(np.int16)
    return d[128,:,0].copy(),d[:,:,1].copy(),d[:,128,2].copy()


@njit(cache=True)
def rgb_out(can,rr,gg,bb):
    _,h,w=can.shape;out=np.empty((h,w,3),np.uint8)
    for y in range(h):
        for x in range(w):
            a=np.int32(can[0,y,x]);cb=can[1,y,x];cr=can[2,y,x]
            out[y,x,0]=min(255,max(0,a+rr[cr]))
            out[y,x,1]=min(255,max(0,a+gg[cb,cr]))
            out[y,x,2]=min(255,max(0,a+bb[cb]))
    return out


@njit(cache=True)
def fovea_paint(cur,a,ix,iy,fx,fy,feather):
    h,w=cur.shape
    # Cache horizontal products once per coarse grid row; fuse vertical
    # interpolation, spatial feather and saturating addition into one pass.
    tmp=np.empty((a.shape[0],w),np.int32)
    for j in range(a.shape[0]):
        for x in range(w):
            i=ix[x];i2=min(i+1,a.shape[1]-1);u=fx[x]
            tmp[j,x]=a[j,i]*(256-u)+a[j,i2]*u
    wx=np.empty(w,np.int32)
    for x in range(w):
        u=abs((2*x+1)/w-1.)
        f=min(1.,max(0.,(1.-u)*255/max(1,feather))) if feather else 1.
        wx[x]=round(256*f*f*(3-2*f))
    for y in range(h):
        j=iy[y];j2=min(j+1,a.shape[0]-1);v=fy[y]
        u=abs((2*y+1)/h-1.)
        f=min(1.,max(0.,(1.-u)*255/max(1,feather))) if feather else 1.
        wy=round(256*f*f*(3-2*f))
        for x in range(w):
            delta=(tmp[j,x]*(256-v)+tmp[j2,x]*v+32768)>>16
            change=(min(wx[x],wy)*delta+128)>>8
            cur[y,x]=min(255,max(0,np.int32(cur[y,x])+change))
