"""Subject-adaptive separable initialization, encoded by two short density maps."""
import zlib
import numpy as np
from numba import njit
from . import macro, entropy, fast

N=16
MAP_BYTES=N


def density(src):
    _,h,w=src.shape
    f=macro.saliency(src,src,max(4,round(max(w,h)/64)))[0]
    grad=f[:,:,3];hf=f[:,:,4]
    # Source sharpness and coherence, not an object classifier.
    focus=grad*np.sqrt(grad/(grad+hf+1))
    out=[]
    for a in (focus.mean(0),focus.mean(1)):
        a=np.interp((np.arange(N)+.5)/N,(np.arange(len(a))+.5)/len(a),a)
        a=np.sqrt(a+1)
        p=np.maximum(1,np.rint(6*a/max(1e-8,np.mean(a)))).astype(np.int32)
        out.append(np.clip(p,1,15).astype(np.uint8))
    return out


def edges(n,k,d):
    ix=np.minimum(N-1,np.arange(n)*N//n)
    cum=np.r_[0,np.cumsum(d[ix],dtype=np.float64)]
    e=np.rint(np.interp(np.linspace(0,cum[-1],k+1),cum,np.arange(n+1))).astype(np.int32)
    e[0]=0;e[-1]=n
    for i in range(1,k):e[i]=max(e[i-1]+1,min(n-k+i,e[i]))
    return e


@njit(cache=True)
def integral(a):
    h,w=a.shape
    out=np.zeros((h+1,w+1),np.int64)
    for y in range(h):
        s=np.int64(0)
        for x in range(w):
            s+=a[y,x];out[y+1,x+1]=s+out[y,x+1]
    return out


@njit(cache=True)
def sample(integ,ex,ey,q):
    out=np.empty((len(ey)-1,len(ex)-1),np.uint8)
    for y in range(len(ey)-1):
        a,b=ey[y],ey[y+1]
        for x in range(len(ex)-1):
            c,d=ex[x],ex[x+1]
            s=integ[b,d]-integ[a,d]-integ[b,c]+integ[a,c]
            den=(b-a)*(d-c)
            out[y,x]=min(255,round(s/(den*q)))
    return out


def weights(n,k,d):
    e=edges(n,k,d)
    u=np.interp(np.arange(n)+.5,(e[:-1]+e[1:])*.5,np.arange(k))
    p=u+.5
    lo=np.maximum(0,(p-2+.5).astype(np.int32));hi=np.minimum(k,(p+2+.5).astype(np.int32))
    pos=lo[:,None]+np.arange(4,dtype=np.int32)[None,:]
    x=np.abs(pos+.5-p[:,None])
    v=np.where(x<1,((1.5*x-2.5)*x)*x+1,np.where(x<2,((-.5*x+2.5)*x-4)*x+2,0.))
    v=np.where(pos<hi[:,None],v,0.);v/=v.sum(axis=1,keepdims=True)
    z=v*(1<<22)
    coef=np.where(z>=0,z+.5,z-.5).astype(np.int32)
    return np.minimum(pos,k-1),coef


def encode(src,target,fraction,magic):
    _,h,w=src.shape
    dx,dy=density(src)
    m=np.concatenate([dx,dy]);map_bytes=(m[::2]|(m[1::2]<<4)).tobytes()
    parts=[macro.HDR.pack(magic,w,h),map_bytes]
    budget=max(32,int(target*fraction)-macro.HDR.size-MAP_BYTES-3*macro.BASE.size)
    for c,share in enumerate((.70,.15,.15)):
        integ=integral(src[c]);q=3 if c==0 else 4
        cap=max(10,int(share*budget));lo=1;hi=min(1024,max(w,h),max(16,round(max(w,h)*.6)));best=None
        while lo<=hi:
            long=(lo+hi)//2
            bw=max(1,round(w*long/max(w,h)));bh=max(1,round(h*long/max(w,h)))
            a=sample(integ,edges(w,bw,dx),edges(h,bh,dy),q)
            pred=a.copy();pred[:,1:]-=a[:,:-1];pred[1:,0]-=a[:-1,0]
            p0=zlib.compress(a.tobytes(),6);p1=zlib.compress(pred.tobytes(),6)
            mode,p=(1,p1) if len(p1)<len(p0) else (0,p0)
            bits=max(1,int(a.max()).bit_length())
            if a.size>=256 and bits<=7:
                pc=entropy.encode(np.ascontiguousarray(a,np.uint16),bits).tobytes()
                if len(pc)<len(p):mode,p=2+bits,pc
            if len(p)<=cap or best is None and long==1:
                best=(bw,bh,q,mode,p);lo=long+1
            else:hi=long-1
        bw,bh,q,mode,p=best
        parts.append(macro.BASE.pack(bw,bh,q,mode,len(p))+p)
    return b"".join(parts)


def decode(stream,w,h):
    i=macro.HDR.size
    if len(stream)<i+MAP_BYTES:raise ValueError("truncated density map")
    b=np.frombuffer(stream[i:i+MAP_BYTES],np.uint8);i+=MAP_BYTES
    d=np.empty(2*N,np.uint8);d[::2]=b&15;d[1::2]=b>>4
    if not d.min():raise ValueError("invalid density map")
    dx,dy=d[:N],d[N:];canvas=np.empty((3,h,w),np.uint8);dims=[]
    for c in range(3):
        if i+macro.BASE.size>len(stream):raise ValueError("truncated base")
        bw,bh,q,mode,n=macro.BASE.unpack_from(stream,i);i+=macro.BASE.size
        if not(1<=bw<=w and 1<=bh<=h and 1<=q<=32 and i+n<=len(stream)):raise ValueError("base")
        p=stream[i:i+n];i+=n
        if mode>=3 and mode<=9:
            a=entropy.decode(np.frombuffer(p,np.uint8),mode-2,bh,bw).astype(np.uint8)
        elif mode<=1:
            a=np.frombuffer(macro.inflate(p,bw*bh),np.uint8).reshape(bh,bw).copy()
        else:raise ValueError("base mode")
        if mode==1:
            a[:,0]=np.cumsum(a[:,0],dtype=np.uint8);a=np.cumsum(a,axis=1,dtype=np.uint8)
        a=np.minimum(a.astype(np.uint16)*q,255).astype(np.uint8)
        if bw!=w:a=fast.horizontal(a,*weights(w,bw,dx))
        if bh!=h:fast.vertical(a,*weights(h,bh,dy),canvas[c])
        else:canvas[c]=a
        dims.append((bw,bh))
    return canvas,i,dims
