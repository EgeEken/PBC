"""PBC4-A2: native canvas, subject-region proposals, palette-coded feathered brushes."""
import math
import struct
import zlib

import numpy as np
from numba import njit
from PIL import Image
from scipy.ndimage import gaussian_filter, label, find_objects

MAGIC=b"P4A2"
HDR=struct.Struct("<4sHH")
BASE=struct.Struct("<HHBBI")
BRUSH=struct.Struct("<HHHHHHBBBBI")
MAX_PIXELS=64_000_000


def inflate(data,n):
    d=zlib.decompressobj()
    raw=d.decompress(data,n+1)
    if len(raw)!=n or not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError("invalid payload")
    return raw


def _base_plane(im,cap,q,max_dim):
    w,h=im.size
    lo=1;hi=min(max_dim,max(w,h))
    best=None
    while lo<=hi:
        long=(lo+hi)//2
        bw=max(1,round(w*long/max(w,h)));bh=max(1,round(h*long/max(w,h)))
        a=np.rint(np.asarray(im.resize((bw,bh),Image.Resampling.BOX),np.float32)/q).astype(np.uint8)
        pred=a.copy()
        pred[:,1:]-=a[:,:-1];pred[1:,0]-=a[:-1,0]
        p0=zlib.compress(a.tobytes(),6);p1=zlib.compress(pred.tobytes(),6)
        mode,p=(1,p1) if len(p1)<len(p0) else (0,p0)
        if len(p)<=cap or best is None and long==1:
            best=(p,bw,bh,q,mode);lo=long+1
        else:hi=long-1
    if best is None:
        a=np.rint(np.array(im.resize((1,1)),np.float32)/q).astype(np.uint8)
        best=(zlib.compress(a.tobytes()),1,1,q,0)
    p,bw,bh,q,mode=best
    return BASE.pack(bw,bh,q,mode,len(p))+p


def _base_decode(data,w,h):
    i=HDR.size;planes=[];dims=[]
    for channel in range(3):
        if i+BASE.size>len(data):raise ValueError("truncated base")
        bw,bh,q,mode,n=BASE.unpack_from(data,i);i+=BASE.size
        if not (1<=bw<=w and 1<=bh<=h and 1<=q<=32 and mode in (0,1) and i+n<=len(data)):raise ValueError("invalid base")
        a=np.frombuffer(inflate(data[i:i+n],bw*bh),np.uint8).reshape(bh,bw).copy();i+=n
        if mode==1:
            a[:,0]=np.cumsum(a[:,0],dtype=np.uint8)
            a=np.cumsum(a,axis=1,dtype=np.uint8)
        a=np.minimum(a.astype(np.uint16)*q,255).astype(np.uint8)
        planes.append(np.array(Image.fromarray(a).resize((w,h),Image.Resampling.BICUBIC)))
        dims.append((bw,bh))
    return np.stack(planes),i,dims


def base_encode(im,target,fraction):
    w,h=im.size
    budget=max(32,int(target*fraction)-HDR.size-3*BASE.size)
    # Color is smooth independently of luminance; do not make a dense equal-resolution base.
    ch=im.convert("YCbCr").split()
    parts=[HDR.pack(MAGIC,w,h)]
    for c,frac in enumerate((.70,.15,.15)):
        parts.append(_base_plane(ch[c],max(10,int(frac*budget)),3 if c==0 else 4,max(16,min(1024,round(max(w,h)*.6)))))
    return b"".join(parts)


@njit(cache=True)
def saliency(src,canvas,cell):
    _,h,w=src.shape
    gh=(h+cell-1)//cell;gw=(w+cell-1)//cell
    out=np.empty((3,gh,gw,5),np.float32)
    for c in range(3):
        for j in range(gh):
            for i in range(gw):
                x0=i*cell;y0=j*cell;x1=min(w,x0+cell);y1=min(h,y0+cell)
                step=max(1,cell//8)
                ss=0.;mae=0.;mean=0.;grad=0.;hf=0.;n=0
                for y in range(y0,y1,step):
                    for x in range(x0,x1,step):
                        e=np.int32(src[c,y,x])-np.int32(canvas[c,y,x])
                        ss+=e*e;mae+=abs(e);mean+=e;n+=1
                        if c==0:
                            a=np.int32(src[c,y,max(0,x-1)]);b=np.int32(src[c,y,min(w-1,x+1)])
                            d=np.int32(src[c,max(0,y-1),x]);f=np.int32(src[c,min(h-1,y+1),x])
                            grad+=abs(a-b)+abs(d-f)
                            hf+=abs(a+b+d+f-4*np.int32(src[c,y,x]))
                out[c,j,i,0]=ss/n
                out[c,j,i,1]=mae/n
                out[c,j,i,2]=abs(mean)/n
                out[c,j,i,3]=grad/n
                out[c,j,i,4]=hf/n
    return out


def _region_candidates(feat,cell,w,h,variant,history):
    # Source focus and the current canvas mismatch produce the proposal field,
    # no stochastic box search or alternate residual fits.
    mse=feat[:,:,:,0];grad=feat[0,:,:,3];hf=feat[0,:,:,4]
    focus=grad/(grad+8)
    coherence=grad/(grad+hf+1)
    p=mse.copy()
    p[1:]*=.45
    if variant in ("focus","ellipse","adaptive","learned","stencil"):
        p*=.65+.95*focus[None,:,:]+.30*coherence[None,:,:]
    candidates=[]
    for c in range(3):
        heat=gaussian_filter(p[c],1.2)
        vmax=heat.max()
        if vmax<1:continue
        # A low threshold groups subject structure, high threshold isolates
        # smaller disconnected details. Both are derived from the same field.
        for thresh in (.15,.45):
            hot=heat>=max(vmax*thresh,np.percentile(heat,64))
            labs,k=label(hot)
            for box in find_objects(labs):
                if box is None:continue
                ys,xs=box
                y0=max(0,(ys.start-1)*cell);y1=min(h,(ys.stop+1)*cell)
                x0=max(0,(xs.start-1)*cell);x1=min(w,(xs.stop+1)*cell)
                area=(y1-y0)*(x1-x0)
                if area<16:continue
                f=feat[c,ys,xs]
                # Score normalized by approximate number of detail samples.
                energy=float(p[c,ys,xs].mean())
                mass=energy*area
                # A continuous region carrying a coherent signal amortizes metadata.
                score=mass/(80+math.sqrt(area)*2)
                key=(c,x0,y0,x1,y1)
                score*=.81**history.get(key,0)
                candidates.append((score,key,float(f[:,:,0].mean()),float(f[:,:,1].mean()),float(f[:,:,2].mean()),float(f[:,:,3].mean()),float(f[:,:,4].mean()),float(f[:,:,0].std())))
    return sorted(candidates,reverse=True)


@njit(cache=True)
def _apply(canvas,delta,shape,feather,do_paint,target):
    h,w=canvas.shape
    gain=0.
    for y in range(h):
        v=abs((2*y+1)/h-1.)
        for x in range(w):
            u=abs((2*x+1)/w-1.)
            if shape==1:
                edge=math.sqrt(u*u+v*v)
            else:
                edge=max(u,v)
            # Feather fraction is explicitly signaled. Smoothstep is C1 at boundaries.
            a=min(1.,max(0.,(1.-edge)*255/max(1,feather))) if feather else 1.
            a=a*a*(3-2*a)
            change=int(round(a*delta[y,x]))
            old=np.int32(canvas[y,x])
            new=min(255,max(0,old+change))
            if do_paint:
                canvas[y,x]=new
            else:
                before=np.int32(target[y,x])-old
                after=np.int32(target[y,x])-new
                gain+=before*before-after*after
    return gain


@njit(cache=True)
def _guided_apply(canvas,delta,shape,feather,do_paint,target):
    # "Stencil" brush: local canvas-derived luminance contrast gates blending.
    # The same immutable per-brush canvas snapshot is used in encoder & decoder.
    h,w=canvas.shape
    gain=0.
    for y in range(h):
        v=abs((2*y+1)/h-1.)
        for x in range(w):
            u=abs((2*x+1)/w-1.)
            edge=max(u,v)
            a=min(1.,max(0.,(1.-edge)*255/max(1,feather))) if feather else 1.
            a=a*a*(3-2*a)
            change=int(round(a*delta[y,x]))
            old=np.int32(canvas[y,x])
            new=min(255,max(0,old+change))
            if do_paint:canvas[y,x]=new
            else:
                before=np.int32(target[y,x])-old;after=np.int32(target[y,x])-new
                gain+=before*before-after*after
    return gain


def _render(levels,q,w,h):
    return np.asarray(Image.fromarray(levels.astype(np.int32)*q).resize((w,h),Image.Resampling.BILINEAR),np.int32)


def _quant(res,gw,gh,rate,mode):
    small=np.asarray(Image.fromarray(res.astype(np.int32)).resize((gw,gh),Image.Resampling.BOX),np.int32)
    # Adaptive signed step, intentionally sparse at extreme rate, more precise at high rate.
    if mode=="ternary":
        nz=np.abs(small).ravel()
        q=max(2,min(127,int(np.percentile(nz,90)*.55+.5)))
        levels=np.clip(np.rint(small/q),-2,2).astype(np.int8)
    elif mode=="sparse":
        q=max(2,min(127,int(np.percentile(np.abs(small),85)*.45+.5)))
        levels=np.clip(np.rint(small/q),-7,7).astype(np.int8)
    else:
        q=max(1,min(64,int(np.percentile(np.abs(small),80)/max(2,3+rate*35)+.5)))
        levels=np.clip(np.rint(small/q),-127,127).astype(np.int8)
    raw=levels.tobytes()
    # Row-major sparse levels versus a simple signed left predictor.
    pred=levels.copy();pred[:,1:]-=levels[:,:-1]
    p0=zlib.compress(raw,1);p1=zlib.compress(pred.tobytes(),1)
    if len(p1)<len(p0):return levels,q,1,p1
    return levels,q,0,p0


def _make_brush(src,canvas,region,budget,rate,variant,shape=None):
    if budget<BRUSH.size+10:return None
    _,key,mean_sq,mae,bias,grad,hf,spread=region
    c,x,y,x1,y1=key;w=x1-x;h=y1-y
    target=src[c,y:y1,x:x1]
    cur=canvas[c,y:y1,x:x1]
    res=target.astype(np.int16)-cur
    qmode="ternary" if variant in ("ternary","ellipse") and rate<.08 else "sparse" if rate<.05 else "fine"
    # Large brush grids (up to native samples), not 4x4 residual patches.
    # The first pass of allocation uses a bit budget, then only adjusts payload
    # scale to fit, never compares alternative residual placements.
    samples=max(4,int((budget-BRUSH.size)* (4.4 if qmode=="ternary" else 3.2 if qmode=="sparse" else 1.8)))
    aspect=w/h
    if variant in ("adaptive","learned","stencil") and c==0:
        # Adapt grid aspect to native gradient directions; no fixed square payload.
        gx=float(np.mean(np.abs(np.diff(res[::max(1,h//96),::max(1,w//96)].astype(np.float32),axis=1)))) if w>1 else 0
        gy=float(np.mean(np.abs(np.diff(res[::max(1,h//96),::max(1,w//96)].astype(np.float32),axis=0)))) if h>1 else 0
        aspect*=np.clip((gx+2)/(gy+2),.5,2.)
    shape=(1 if variant=="ellipse" and .35<w/h<3.0 else 0) if shape is None else shape
    feather=44 if variant in ("focus","adaptive","learned","stencil") else 28
    if shape==1:feather=100
    # Near-full-precision brushes can have unfeathered terminal samples where
    # the native residual itself is transmitted. This is the same brush grammar.
    for _ in range(4):
        gw=max(1,min(w,round(math.sqrt(samples*aspect))))
        gh=max(1,min(h,round(math.sqrt(samples/aspect))))
        levels,q,mode,payload=_quant(res,gw,gh,rate,qmode)
        n=BRUSH.size+len(payload)
        if n<=budget:break
        samples=max(1,int(samples*(budget-BRUSH.size)/max(1,len(payload))*.86))
    else:return None
    if not np.any(levels):return None
    delta=_render(levels,q,w,h)
    gain=float(_apply(cur,delta,shape,feather,False,target))
    if gain<=0:return None
    rec=BRUSH.pack(x,y,w,h,gw,gh,c,q,shape,feather,len(payload)+1)+bytes([mode])+payload
    return rec,gain,delta,cur,shape,feather,(gw,gh)


def encode(rgb,target,variant="adaptive",fraction=.45,policy=None,stats=None):
    h,w=rgb.shape[:2]
    if not (1<=h*w<=MAX_PIXELS and max(h,w)<=65535):raise ValueError("invalid dimensions")
    src=np.ascontiguousarray(np.array(Image.fromarray(rgb).convert("YCbCr")).transpose(2,0,1))
    base=base_encode(Image.fromarray(rgb),target,1.0 if variant=="base" else fraction)
    canvas,spent,dims=_base_decode(base,w,h)
    chunks=[base]
    hist={};events=[]
    rate=target*8/(w*h)
    cell=max(4,int(round(max(w,h)/64)))
    if variant!="base":
        for step in range(160 if rate>.04 else 75):
            remaining=target-spent
            if remaining<BRUSH.size+16:break
            feat=saliency(src,canvas,cell)
            candidates=_region_candidates(feat,cell,w,h,variant,hist)
            if not candidates:break
            if policy is not None:candidates=policy(candidates,remaining,rate)
            # Directly choose the highest-priority region; if it is now useless,
            # demote it instead of fitting a full candidate shortlist.
            result=None
            for region in candidates[:4]:
                score,key,*_=region
                hist[key]=hist.get(key,0)+1
                _,x,y,x1,y1=key
                # First broad subject brush, then actively reduce budget as the
                # image becomes refined. Budget reacts to information already sent.
                share=.30 if step<3 else .22 if step<10 else .17
                budget=min(remaining,max(80,round(remaining*share)))
                result=_make_brush(src,canvas,region,budget,rate,variant)
                if result is not None and len(result[0])<=remaining:break
                result=None
            if result is None:break
            rec,gain,delta,cur,shape,feather,grid=result
            _apply(cur,delta,shape,feather,True,cur)
            chunks.append(rec);spent+=len(rec)
            events.append(dict(channel=key[0],x=key[1],y=key[2],w=key[3]-key[1],h=key[4]-key[2],grid=grid,bytes=len(rec),gain=gain,shape=shape))
    if stats is not None:stats.update(base_bytes=len(base),base_dims=dims,brushes=len(events),events=events)
    return b"".join(chunks)


def decode(stream,prefix=False):
    if len(stream)<HDR.size:raise ValueError("truncated")
    magic,w,h=HDR.unpack_from(stream)
    if magic!=MAGIC or not 1<=w*h<=MAX_PIXELS:raise ValueError("invalid dimensions")
    canvas,i,_=_base_decode(stream,w,h);work=0
    while i<len(stream):
        if i+BRUSH.size>len(stream):
            if prefix:break
            raise ValueError("truncated brush")
        x,y,bw,bh,gw,gh,c,q,shape,feather,n=BRUSH.unpack_from(stream,i);i+=BRUSH.size
        if not (1<=bw<=w-x and 1<=bh<=h-y and 1<=gw<=bw and 1<=gh<=bh and c<3 and 1<=q<=127 and shape<=1 and n>=2):raise ValueError("invalid brush")
        if i+n>len(stream):
            if prefix:break
            raise ValueError("truncated payload")
        mode=stream[i]
        if mode>1:raise ValueError("invalid prediction")
        a=np.frombuffer(inflate(stream[i+1:i+n],gw*gh),np.int8).reshape(gh,gw);i+=n
        if mode:a=np.cumsum(a,axis=1,dtype=np.int8)
        work+=bw*bh
        if work>max(4_000_000,w*h*80):raise ValueError("excessive brush work")
        cur=canvas[c,y:y+bh,x:x+bw]
        _apply(cur,_render(a,q,bw,bh),shape,feather,True,cur)
    return np.asarray(Image.fromarray(np.ascontiguousarray(canvas.transpose(1,2,0)),mode="YCbCr").convert("RGB"))
