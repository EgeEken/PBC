"""Native foveated brushes fitted to their actual synthesis operator."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import math
import zlib

import numpy as np
from numba import njit
from PIL import Image

from . import macro, entropy, fast, warped

MAGIC=b"P4R1"
WARP_MAGIC=b"P4R2"
VARIANTS=("project3","project7","repaint","ink","warp_project3","warp_ink","learned","uniform_learned","warp_learned","global_learned","layered","layered35")
HDR,BRUSH=macro.HDR,macro.BRUSH


def coordinates(w,h,gw,gh,cx,cy,feather):
    def axis(n,k,c):
        e=macro._knots(n,k,c)
        u=np.interp(np.arange(n)+.5,(e[:-1]+e[1:])*.5,np.arange(k))
        i=u.astype(np.int32)
        f=np.rint((u-i)*256).astype(np.int32)
        a=np.minimum(1.,np.maximum(0.,(1.-np.abs((2*np.arange(n)+1)/n-1.))*255/max(1,feather))) if feather else np.ones(n)
        taper=np.rint(256*a*a*(3-2*a)).astype(np.int32)
        return i,f,taper
    ix,fx,wx=axis(w,gw,cx);iy,fy,wy=axis(h,gh,cy)
    return ix,iy,fx,fy,wx,wy


@njit(cache=True)
def project(src,cur,a,ix,iy,fx,fy,wx,wy,step):
    """One regularized adjoint update, initialized from full-region area means."""
    gh,gw=a.shape;h,w=src.shape
    grad=np.zeros(a.shape,np.float32);mass=np.zeros_like(grad)
    for y in range(step//2,h,step):
        j=iy[y];j1=min(j+1,gh-1);v=fy[y]/256.
        for x in range(step//2,w,step):
            i=ix[x];i1=min(i+1,gw-1);u=fx[x]/256.
            taper=min(wx[x],wy[y])/256.
            p00=(1-u)*(1-v);p01=u*(1-v);p10=(1-u)*v;p11=u*v
            estimate=taper*(p00*a[j,i]+p01*a[j,i1]+p10*a[j1,i]+p11*a[j1,i1])
            err=(np.int32(src[y,x])-np.int32(cur[y,x])-estimate)*taper
            grad[j,i]+=err*p00;grad[j,i1]+=err*p01;grad[j1,i]+=err*p10;grad[j1,i1]+=err*p11
            mass[j,i]+=taper*p00;mass[j,i1]+=taper*p01;mass[j1,i]+=taper*p10;mass[j1,i1]+=taper*p11
    out=np.empty_like(a)
    for j in range(gh):
        for i in range(gw):
            v=a[j,i]+1.5*grad[j,i]/max(1.,mass[j,i])
            out[j,i]=min(255,max(-255,v))
    return out


@njit(cache=True,inline="always")
def contrast_weight(f,d):
    # A monotone narrower transition only for a sufficiently strong, coded edge.
    if abs(d)<32:return f
    strength=min(192,(abs(d)-32)*4)
    sharpened=min(256,max(0,2*f-128))
    return (f*(256-strength)+sharpened*strength+128)>>8


@njit(cache=True)
def paint(cur,src,a,ix,iy,fx,fy,wx,wy,kind,apply,evaluate=False):
    h,w=cur.shape;gh,gw=a.shape;gain=0.
    # Separable horizontal interpolation, then vertical paint. No native delta allocation.
    tmp=np.empty((gh,w),np.int32)
    for j in range(gh):
        for x in range(w):
            i=ix[x];i1=min(i+1,gw-1);u=fx[x]
            if kind==2:u=contrast_weight(u,a[j,i1]-a[j,i])
            tmp[j,x]=a[j,i]*(256-u)+a[j,i1]*u
    for y in range(h):
        j=iy[y];j1=min(j+1,gh-1)
        for x in range(w):
            v=fy[y]
            if kind==2:v=contrast_weight(v,(tmp[j1,x]-tmp[j,x])>>8)
            val=(tmp[j,x]*(256-v)+tmp[j1,x]*v+32768)>>16
            old=np.int32(cur[y,x])
            delta=val if kind==0 else val-old
            new=min(255,max(0,old+((min(wx[x],wy[y])*delta+128)>>8)))
            if evaluate or not apply:
                before=np.int32(src[y,x])-old;after=np.int32(src[y,x])-new
                gain+=before*before-after*after
            if apply:cur[y,x]=new
    return gain


def pigments(samples,k,absolute):
    values=np.clip(np.rint(samples),0 if absolute else -255,255).astype(np.int16)
    hist=np.bincount((values+255).ravel(),minlength=511)
    x=np.arange(-255,256,dtype=np.float64)
    if absolute:
        cum=np.cumsum(hist)
        p=np.searchsorted(cum,(np.arange(k)+.5)*cum[-1]/k)-255
    else:
        p=[0]
        for sign in (-1,1):
            weights=hist[x*sign>0];vx=x[x*sign>0]
            if not weights.sum():
                p.extend([sign]*(k//2));continue
            cum=np.cumsum(weights)
            p.extend(vx[np.searchsorted(cum,(np.arange(k//2)+.5)*cum[-1]/(k//2))])
        p=np.sort(p)
    p=np.asarray(p,dtype=np.float64)
    for _ in range(4):
        rank=np.searchsorted((p[1:]+p[:-1])*.5,x)
        n=np.bincount(rank,weights=hist,minlength=k)
        total=np.bincount(rank,weights=hist*x,minlength=k)
        p=np.where(n>0,total/np.maximum(n,1),p)
        if not absolute:p[k//2]=0
        p.sort()
    pal=np.unique(np.rint(p).astype(np.int16))
    ranks=np.searchsorted((pal[1:]+pal[:-1])*.5,values).astype(np.uint8)
    return pal,ranks


def payload(pal,ranks):
    k=len(pal);bits=max(1,(k-1).bit_length())
    raw=ranks.tobytes()
    p=zlib.compress(raw,1);code=0
    packbits=2 if bits<=2 else 4
    per=8//packbits
    flat=np.pad(ranks.ravel(),(0,(-ranks.size)%per)).reshape(-1,per)
    packed=np.sum(flat.astype(np.uint16)<<np.arange(0,8,packbits,dtype=np.uint16),axis=1).astype(np.uint8).tobytes()
    pp=zlib.compress(packed,1)
    if len(pp)<len(p):p,code=pp,1
    if ranks.size>=128 and k>1:
        pc=entropy.encode(np.ascontiguousarray(ranks,np.uint16),bits).tobytes()
        if len(pc)<len(p):p,code=pc,2
    return bytes([k,code])+pal.astype("<i2").tobytes()+p


def read_payload(p,gw,gh,kind):
    if len(p)<4:raise ValueError("truncated pigments")
    k,code=p[:2]
    if not 1<=k<=8 or code>2 or len(p)<=2+2*k:raise ValueError("invalid pigments")
    pal=np.frombuffer(p[2:2+2*k],"<i2").astype(np.int32)
    if pal.min()<(0 if kind else -255) or pal.max()>255:raise ValueError("pigment range")
    p=p[2+2*k:];bits=max(1,(k-1).bit_length());n=gw*gh
    if code==0:ranks=np.frombuffer(macro.inflate(p,n),np.uint8)
    elif code==1:
        b=2 if bits<=2 else 4;per=8//b
        raw=np.frombuffer(macro.inflate(p,(n+per-1)//per),np.uint8)
        ranks=((raw[:,None]>>np.arange(0,8,b,dtype=np.uint8))&((1<<b)-1)).ravel()[:n]
    else:ranks=entropy.decode(np.frombuffer(p,np.uint8),bits,gh,gw).ravel()
    if ranks.max()>=k:raise ValueError("invalid pigment rank")
    return pal[ranks].reshape(gh,gw)


def brush_features(src,canvas,region,cap,rate):
    _,key,mse,mae,bias,grad,hf,spread=region
    c,x,y,x1,y1=key;w=x1-x;h=y1-y
    a=src[c,y:y1:max(1,h//96),x:x1:max(1,w//96)]
    b=canvas[c,y:y1:max(1,h//96),x:x1:max(1,w//96)]
    hist=np.bincount((a>>3).ravel(),minlength=32)/a.size
    peak=np.sort(hist)[-4:].sum()
    delta=a.astype(np.float32)-b
    return np.array([float(c==0),math.log(w*h),math.log(w/h),math.log1p(cap),
        math.log1p(rate*1000),math.log1p(mse),math.log1p(mae),bias/(mae+1),
        math.log1p(grad),math.log1p(hf),math.log1p(spread),math.log1p(float(a.std())),
        math.log1p(float(b.std())),peak,float((hist* -np.log2(hist+1e-10)).sum()),
        math.log1p(float(delta.std()))],np.float64)


def base_features(src,rate):
    f=macro.saliency(src,src,max(4,round(max(src.shape[1:])/64)))[0]
    grad=f[:,:,3];hf=f[:,:,4]
    focus=grad*np.sqrt(grad/(grad+hf+1))
    yy,xx=np.indices(focus.shape);mass=focus.sum()+1e-8
    # Relative spread along each axis and how concentrated the sharp structure is.
    x=xx/max(1,focus.shape[1]-1);y=yy/max(1,focus.shape[0]-1)
    vx=np.sum(focus*(x-(focus*x).sum()/mass)**2)/mass
    vy=np.sum(focus*(y-(focus*y).sum()/mass)**2)/mass
    return np.array([math.log1p(rate*1000),math.log(src.shape[1]*src.shape[2]/1e6),
        math.log1p(float(grad.mean())),math.log1p(float(hf.mean())),float(grad.std()/(grad.mean()+1)),
        float(focus.mean(0).std()/(focus.mean()+1)),float(focus.mean(1).std()/(focus.mean()+1)),
        float(vx),float(vy),float((grad>8).mean())],np.float64)


def global_features(src,rate):
    a=src[0,::max(1,src.shape[1]//256),::max(1,src.shape[2]//256)]
    hist=np.bincount((a>>3).ravel(),minlength=32)/a.size
    return np.r_[base_features(src,rate),np.sort(hist)[-4:].sum(),
        (hist* -np.log2(hist+1e-10)).sum(),math.log1p(float(a.std()))]


@lru_cache(maxsize=1)
def model():
    return json.loads(Path(__file__).with_name("refine_model.json").read_text())


def predict(head,features):
    m=model()[head]
    return float(np.r_[(features-np.asarray(m["mean"]))/np.asarray(m["std"]),1]@np.asarray(m["weights"]))



@njit(cache=True)
def integral_samples(integ,ex,ey):
    out=np.empty((len(ey)-1,len(ex)-1),np.int32)
    for y in range(len(ey)-1):
        a,b=ey[y],ey[y+1]
        for x in range(len(ex)-1):
            c,d=ex[x],ex[x+1]
            v=integ[b,d]-integ[a,d]-integ[b,c]+integ[a,c]
            out[y,x]=round(v/((b-a)*(d-c)))
    return out


def fit(src,canvas,region,cap,rate,variant):
    _,key,_,_,_,grad,hf,_=region
    c,x,y,x1,y1=key;w=x1-x;h=y1-y
    target=src[c,y:y1,x:x1];cur=canvas[c,y:y1,x:x1]
    res=target.astype(np.int16)-cur
    kind=0 if variant.startswith("project") else 1 if variant=="repaint" else 2
    k=3 if variant=="project3" else 7 if variant=="project7" else 4 if variant=="ink" else 8
    feather=44
    heat=np.asarray(Image.fromarray(np.abs(res).astype(np.int32)).resize((8,8),Image.Resampling.BOX),np.float64)
    total=heat.sum()+1e-8
    center=tuple(int(np.clip(((heat.sum(axis)*np.arange(8)).sum()/total+.5)*255/8,0,255)) for axis in (0,1))
    aspect=w/h
    if c==0:
        rr=res[::max(1,h//96),::max(1,w//96)]
        gx=float(np.mean(np.abs(np.diff(rr,axis=1)))) if rr.shape[1]>1 else 0
        gy=float(np.mean(np.abs(np.diff(rr,axis=0)))) if rr.shape[0]>1 else 0
        aspect*=np.clip((gx+2)/(gy+2),.5,2.)
    overhead=BRUSH.size+2
    if cap<overhead+2*k+8:return None
    samples=max(4,(cap-overhead-2*k)*(12 if k<=4 else 8));best=None;tried=set()
    sampling_src=target if kind else res
    integ=warped.integral(sampling_src) if w*h>=262144 and cap>=256 else None
    for _ in range(4):
        gw=max(1,min(w,round(math.sqrt(samples*aspect))));gh=max(1,min(h,round(math.sqrt(samples/aspect))))
        if (gw,gh) in tried:break
        tried.add((gw,gh))
        coords=coordinates(w,h,gw,gh,*center,feather)
        small=integral_samples(integ,macro._knots(w,gw,center[0]),macro._knots(h,gh,center[1])) if integ is not None else macro._fovea_sample(sampling_src,gw,gh,*center)
        if kind==0:
            step=max(1,int(math.sqrt(w*h/max(250_000,12*gw*gh))))
            small=project(target,cur,small.astype(np.float32),*coords,step)
        pal,ranks=pigments(small,k,kind!=0)
        p=payload(pal,ranks);n=overhead+len(p)
        if n<=cap:
            a=pal[ranks].astype(np.int32)
            if best is None or gw*gh>best[0]*best[1]:best=(gw,gh,a,coords,p)
            if n>=cap*.87 or gw*gh>=w*h:break
            samples=max(samples+4,int(samples*min(2.2,(cap-overhead)/max(1,len(p)))*.97))
        else:samples=max(1,int(samples*(cap-overhead)/max(1,len(p))*.89))
    if best is None:return None
    gw,gh,a,coords,p=best
    gain=paint(cur,target,a,*coords,kind,True,True)
    if gain<=0:
        cur[:]=target.astype(np.int16)-res
        return None
    p=bytes(center)+p
    return BRUSH.pack(x,y,w,h,gw,gh,c,1,kind,feather,len(p))+p,gain,gw*gh,kind


def encode(rgb,target,variant,fraction,stats=None):
    if variant not in VARIANTS:raise ValueError("unknown variant")
    h,w=rgb.shape[:2]
    if not 1<=h*w<=macro.MAX_PIXELS or max(w,h)>65535:raise ValueError("dimensions")
    src=np.ascontiguousarray(np.array(Image.fromarray(rgb).convert("YCbCr")).transpose(2,0,1))
    rate=target*8/(w*h)
    layered=variant in ("layered","layered35")
    graphic=layered and global_features(src,rate)[-3]>.78
    if graphic and variant=="layered35":fraction=.35
    if variant=="global_learned":
        features=global_features(src,rate)
        variants=("project3","ink","warp_project3","warp_ink")
        variant=variants[int(np.argmax([0.,*(predict(v,features) for v in variants[1:])]))]
    use_warp=(layered and not graphic) or variant.startswith("warp_") or (variant=="learned" and predict("base",base_features(src,rate))>0)
    if variant in ("uniform_learned","warp_learned","global_learned","layered","layered35"):variant="learned"
    elif variant.startswith("warp_"):variant=variant[5:]
    base=warped.encode(src,target,fraction,WARP_MAGIC) if use_warp else MAGIC+macro.base_encode(Image.fromarray(rgb),target,fraction)[4:]
    canvas,spent,dims=warped.decode(base,w,h) if use_warp else macro._base_decode(base,w,h,True)
    chunks=[base];hist={};events=[]
    rate=target*8/(w*h);cell=max(4,round(max(w,h)/64))
    for step in range(160 if rate>.04 else 75):
        remaining=target-spent
        if remaining<BRUSH.size+18:break
        feat=macro.saliency(src,canvas,cell)
        candidates=macro._region_candidates(feat,cell,w,h,"fovea_full",hist)
        result=None
        for region in candidates[:4]:
            _,key,*_=region;hist[key]=hist.get(key,0)+1
            cap=min(remaining,max(80,round(remaining*(.30 if step<3 else .22 if step<10 else .17))))
            if layered:choice="ink" if graphic and step<4 else "project3"
            elif variant=="learned":choice="ink" if predict("brush",brush_features(src,canvas,region,cap,rate))>0 else "project3"
            else:choice=variant
            result=fit(src,canvas,region,cap,rate,choice)
            if layered and choice=="ink" and result is None:result=fit(src,canvas,region,cap,rate,"project3")
            if result is not None:break
        if result is None:break
        rec,gain,grid,kind=result;chunks.append(rec);spent+=len(rec)
        events.append(dict(bounds=key,bytes=len(rec),gain=gain,samples=grid,kind=kind))
    if stats is not None:stats.update(base_bytes=len(base),base_dims=dims,events=events,canvas_sha256=hashlib.sha256(canvas.tobytes()).hexdigest())
    stream=b"".join(chunks)
    if len(stream)>target:raise ValueError("budget exceeded")
    return stream


def decode(stream,return_canvas=False,prefix=False):
    if len(stream)<HDR.size:raise ValueError("truncated")
    magic,w,h=HDR.unpack_from(stream)
    if magic not in (MAGIC,WARP_MAGIC) or not 1<=w*h<=macro.MAX_PIXELS:raise ValueError("dimensions")
    canvas,i,_=warped.decode(stream,w,h) if magic==WARP_MAGIC else macro._base_decode(stream,w,h,True);work=0
    while i<len(stream):
        if i+BRUSH.size>len(stream):
            if prefix:break
            raise ValueError("truncated brush")
        x,y,bw,bh,gw,gh,c,q,kind,feather,n=BRUSH.unpack_from(stream,i);i+=BRUSH.size
        if not(1<=bw<=w-x and 1<=bh<=h-y and c<3 and q==1 and kind<=2 and 1<=gw<=bw and 1<=gh<=bh and n>=6):raise ValueError("brush")
        if i+n>len(stream):
            if prefix:break
            raise ValueError("truncated payload")
        p=stream[i:i+n];i+=n
        work+=bw*bh
        if work>max(4_000_000,w*h*80):raise ValueError("excessive brush work")
        cur=canvas[c,y:y+bh,x:x+bw]
        a=read_payload(p[2:],gw,gh,kind)
        coords=coordinates(bw,bh,gw,gh,p[0],p[1],feather)
        if kind==0:fast.fovea_paint(cur,a,*coords[:4],feather)
        else:paint(cur,cur,a,*coords,kind,True)
    return canvas if return_canvas else fast.rgb_out(canvas,*fast.color_tables())
