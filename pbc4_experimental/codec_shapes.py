"""PBC4-A shape experiment: intrinsic ribbons and soft irregular stencils."""
import math
import hashlib
import zlib
import numpy as np
from numba import njit
from PIL import Image
from . import macro
from . import fast
from . import entropy

MAGIC=b"P4B1"
HDR,BRUSH=macro.HDR,macro.BRUSH
VARIANTS=("straight","curved","stencil","router")

def palette(small):
    amps=[]
    for a in (-small[small<0],small[small>0]):
        q=max(2,min(127,int(np.percentile(a,75)+.5))) if a.size else 1
        for _ in range(2):
            active=a[a>=q*.5]
            if active.size:q=max(2,min(127,int(active.mean()+.5)))
        amps.append(q)
    an,ap=amps
    r=np.ones(small.shape,np.uint16)
    r[small>=ap*.5]=2;r[small<=-an*.5]=0
    pc=entropy.encode(r,2).tobytes();pz=zlib.compress(r.astype(np.uint8).tobytes(),1)
    return np.array([-an,0,ap],np.int32)[r],2 if len(pc)<len(pz) else 3,bytes(amps)+(pc if len(pc)<len(pz) else pz)

def heatmap(res,n=12):
    return np.asarray(Image.fromarray(np.abs(res).astype(np.int32)).resize((n,n),Image.Resampling.BOX),np.float64)

def geometry(heat,w,h,variant):
    yy,xx=np.indices(heat.shape);mass=heat+1e-6
    mx=(mass*xx).sum()/mass.sum();my=(mass*yy).sum()/mass.sum()
    vx=(mass*(xx-mx)**2).sum()/mass.sum()*w*w
    vy=(mass*(yy-my)**2).sum()/mass.sum()*h*h
    if variant=="router":
        concentration=float(np.sort(heat.ravel())[-heat.size//4:].sum()/(heat.sum()+1e-6))
        if max(vx,vy)>2.7*max(1,min(vx,vy)) and concentration>.40:variant="curved"
        elif concentration>.55:variant="stencil"
        else:return 2,b""
    if variant=="stencil":
        # Coarse source-derived opacity, not a decoder-side segmentation model.
        a=np.asarray(Image.fromarray(heat.astype(np.float32)).resize((8,8),Image.Resampling.BILINEAR))
        lo=np.percentile(a,25);hi=max(lo+1,np.percentile(a,85))
        mask=np.clip(np.rint((a-lo)/(hi-lo)*3),0,3).astype(np.uint8)
        mask[a>hi]=3
        packed=(mask.ravel()[::4]|mask.ravel()[1::4]<<2|mask.ravel()[2::4]<<4|mask.ravel()[3::4]<<6)
        center=(int(np.clip((mx+.5)*255/heat.shape[1],0,255)),int(np.clip((my+.5)*255/heat.shape[0],0,255)))
        return 5,bytes(center)+packed.tobytes()
    trans=bool(vx>vy)
    a=heat.T if trans else heat
    n=2 if variant=="straight" else 5
    edges=[]
    for t in np.linspace(0,a.shape[0]-1,n):
        weights=np.exp(-.5*((np.arange(a.shape[0])-t)/max(1,a.shape[0]/n))**2)
        profile=(a*weights[:,None]).sum(0)
        # Discard diffuse low-energy tails, with soft support and padding.
        profile=np.maximum(0,profile-.45*np.percentile(profile,40))
        c=np.r_[0,np.cumsum(profile+1e-6)]
        lo,hi=np.interp([.10*c[-1],.90*c[-1]],c,np.linspace(0,255,len(c)))
        lo=max(0,round(lo-14));hi=min(255,round(hi+14))
        if hi-lo<36:lo=max(0,lo-18);hi=min(255,hi+18)
        edges.extend((lo,hi))
    return 4,bytes([int(trans),n,*edges])

def spans(params,w,h):
    n=params[1]
    a=np.frombuffer(params[2:],np.uint8).reshape(n,2)
    t=np.linspace(0,h-1,n)
    lo=np.floor(np.interp(np.arange(h),t,a[:,0])*w/255).astype(np.int32)
    hi=np.ceil(np.interp(np.arange(h),t,a[:,1])*w/255).astype(np.int32)
    return np.minimum(lo,w-1),np.clip(hi,lo+1,w)

@njit(cache=True)
def ribbon_sample(res,lo,hi,gw,gh):
    h,w=res.shape
    sums=np.zeros((gh,gw),np.float64);counts=np.zeros((gh,gw),np.int32)
    stride=max(1,min(h//gh,w//gw)//2)
    for y in range(0,h,stride):
        j=min(gh-1,int((y+.5)*gh/h))
        a,b=lo[y],hi[y]
        for x in range(a,b,stride):
            i=min(gw-1,int((x-a+.5)*gw/(b-a)))
            sums[j,i]+=res[y,x];counts[j,i]+=1
    return np.rint(sums/np.maximum(counts,1)).astype(np.int32)

@njit(cache=True)
def ribbon_paint(cur,target,a,lo,hi,feather,paint):
    h,w=cur.shape;gh,gw=a.shape;gain=0.
    for y in range(h):
        v=max(0.,min(gh-1.,(y+.5)*gh/h-.5));j=int(v);j2=min(j+1,gh-1);fv=round((v-j)*256)
        wy=min(1.,(1.-abs((2*y+1)/h-1.))*255/max(1,feather))
        start,end=lo[y],hi[y];span=end-start
        for x in range(start,end):
            px=(x-start+.5)/span
            u=max(0.,min(gw-1.,px*gw-.5));i=int(u);i2=min(i+1,gw-1);fu=round((u-i)*256)
            d=((a[j,i]*(256-fu)+a[j,i2]*fu)*(256-fv)+(a[j2,i]*(256-fu)+a[j2,i2]*fu)*fv+32768)>>16
            wa=min(wy,1.,(1.-abs(2*px-1))*255/max(1,feather))
            weight=round(256*wa*wa*(3-2*wa))
            old=np.int32(cur[y,x]);new=min(255,max(0,old+((weight*d+128)>>8)))
            if paint:cur[y,x]=new
            else:
                before=np.int32(target[y,x])-old;after=np.int32(target[y,x])-new
                gain+=before*before-after*after
    return gain

def stencil_alpha(params,w,h):
    p=np.frombuffer(params[2:],np.uint8)
    a=((p[:,None]>>np.array([0,2,4,6],np.uint8))&3).reshape(8,8)*85
    return np.asarray(Image.fromarray(a).resize((w,h),Image.Resampling.BILINEAR))

@njit(cache=True)
def stencil_paint(cur,target,delta,alpha,feather,paint):
    h,w=cur.shape;gain=0.
    wx=np.empty(w,np.int32)
    for x in range(w):
        f=min(1.,(1.-abs((2*x+1)/w-1.))*255/max(1,feather))
        wx[x]=round(256*f*f*(3-2*f))
    for y in range(h):
        f=min(1.,(1.-abs((2*y+1)/h-1.))*255/max(1,feather))
        wy=round(256*f*f*(3-2*f))
        for x in range(w):
            weight=(min(wx[x],wy)*np.int32(alpha[y,x])+127)//255
            old=np.int32(cur[y,x]);new=min(255,max(0,old+((weight*delta[y,x]+128)>>8)))
            if paint:cur[y,x]=new
            else:
                before=np.int32(target[y,x])-old;after=np.int32(target[y,x])-new
                gain+=before*before-after*after
    return gain

def fit_brush(src,canvas,region,cap,rate,variant):
    _,key,*_=region
    c,x,y,x1,y1=key;w=x1-x;h=y1-y
    target=src[c,y:y1,x:x1];cur=canvas[c,y:y1,x:x1]
    res=target.astype(np.int16)-cur
    shape,params=geometry(heatmap(res),w,h,variant)
    if shape==2:
        r=macro._make_brush(src,canvas,region,cap,rate,"fovea_full")
        if r is None:return None
        rec,gain,delta,cur,_,feather,grid=r
        macro._apply(cur,delta,2,feather,True,cur)
        return rec,gain,grid,2
    overhead=BRUSH.size+1+len(params)
    if cap<overhead+12:return None
    if shape==4:
        trans=params[0];rr=res.T if trans else res
        dest=cur.T if trans else cur;truth=target.T if trans else target
        hh,ww=rr.shape;lo,hi=spans(params,ww,hh)
        aspect=max(1,float(np.mean(hi-lo)))/hh
        def sample(gw,gh):return ribbon_sample(rr,lo,hi,gw,gh)
        def paint(a,apply):return ribbon_paint(dest,truth,a,lo,hi,44,apply)
    else:
        hh,ww=h,w;aspect=w/h
        alpha=stencil_alpha(params,w,h);center=params[:2]
        weighted=res.astype(np.int32)*alpha
        def sample(gw,gh):
            den=macro._fovea_sample(alpha,gw,gh,*center)
            num=macro._fovea_sample(weighted,gw,gh,*center)
            return np.rint(num/np.maximum(den,1)).astype(np.int32)
        def paint(a,apply):
            delta=macro._fovea_render(a,1,w,h,*center)
            return stencil_paint(cur,target,delta,alpha,44,apply)
    samples=max(4,(cap-overhead)*12);best=None;tried=set()
    for _ in range(5):
        gw=max(1,min(ww,round(math.sqrt(samples*aspect))))
        gh=max(1,min(hh,round(math.sqrt(samples/aspect))))
        if (gw,gh) in tried:break
        tried.add((gw,gh))
        a,mode,p=palette(sample(gw,gh));n=overhead+len(p)
        if n<=cap:
            if best is None or gw*gh>best[0]*best[1]:best=(gw,gh,a,mode,p)
            if n>=cap*.88 or gw*gh==ww*hh:break
            samples=max(samples+4,int(samples*min(2.2,(cap-overhead)/max(1,len(p)))*.97))
        else:samples=max(1,int(samples*(cap-overhead)/max(1,len(p))*.90))
    if best is None:return None
    gw,gh,a,mode,p=best
    gain=paint(a,False)
    if gain<=0:return None
    paint(a,True)
    p=bytes([mode])+params+p
    return BRUSH.pack(x,y,w,h,gw,gh,c,1,shape,44,len(p))+p,gain,(gw,gh),shape

def encode(rgb,target,variant,fraction=.45,stats=None):
    if variant not in VARIANTS:raise ValueError("unknown variant")
    h,w=rgb.shape[:2]
    if not 1<=h*w<=macro.MAX_PIXELS or max(w,h)>65535:raise ValueError("dimensions")
    src=np.ascontiguousarray(np.array(Image.fromarray(rgb).convert("YCbCr")).transpose(2,0,1))
    base=MAGIC+macro.base_encode(Image.fromarray(rgb),target,fraction)[4:]
    canvas,spent,dims=macro._base_decode(base,w,h,True)
    chunks=[base];hist={};events=[]
    rate=target*8/(w*h);cell=max(4,round(max(w,h)/64))
    for step in range(160 if rate>.04 else 75):
        remaining=target-spent
        if remaining<BRUSH.size+16:break
        feat=macro.saliency(src,canvas,cell)
        candidates=macro._region_candidates(feat,cell,w,h,"fovea_full",hist)
        result=None
        for region in candidates[:4]:
            _,key,*_=region;hist[key]=hist.get(key,0)+1
            cap=min(remaining,max(80,round(remaining*(.30 if step<3 else .22 if step<10 else .17))))
            result=fit_brush(src,canvas,region,cap,rate,variant)
            if result is not None:break
        if result is None:break
        rec,gain,grid,shape=result
        chunks.append(rec);spent+=len(rec)
        events.append(dict(channel=key[0],x=key[1],y=key[2],w=key[3]-key[1],h=key[4]-key[2],grid=grid,bytes=len(rec),gain=gain,shape=shape))
    if stats is not None:stats.update(base_bytes=len(base),base_dims=dims,brushes=len(events),events=events,canvas_sha256=hashlib.sha256(canvas.tobytes()).hexdigest())
    return b"".join(chunks)

def decode(stream,return_canvas=False):
    if len(stream)<HDR.size:raise ValueError("truncated")
    magic,w,h=HDR.unpack_from(stream)
    if magic!=MAGIC or not 1<=w*h<=macro.MAX_PIXELS:raise ValueError("dimensions")
    canvas,i,_=macro._base_decode(stream,w,h,True);work=0
    while i<len(stream):
        if i+BRUSH.size>len(stream):raise ValueError("truncated record")
        x,y,bw,bh,gw,gh,c,q,shape,feather,n=BRUSH.unpack_from(stream,i);i+=BRUSH.size
        if not(1<=bw<=w-x and 1<=bh<=h-y and c<3 and q==1 and shape in (2,4,5) and n>=6 and i+n<=len(stream)):raise ValueError("record")
        mode=stream[i];p=stream[i+1:i+n];i+=n
        k=2 if shape==2 else 18 if shape==5 else 2+2*p[1]
        if len(p)<k+3:raise ValueError("parameters")
        params,p=p[:k],p[k:];cur=canvas[c,y:y+bh,x:x+bw]
        if shape==4:
            if params[0]>1 or params[1] not in (2,5) or any(l>=r for l,r in zip(params[2::2],params[3::2])):raise ValueError("ribbon")
            if params[0]:cur=cur.T
        hh,ww=cur.shape
        if not(1<=gw<=ww and 1<=gh<=hh and mode in (2,3) and 1<=p[0]<=127 and 1<=p[1]<=127):raise ValueError("palette")
        work+=bw*bh
        if work>max(4_000_000,w*h*80):raise ValueError("excessive brush work")
        r=entropy.decode(np.frombuffer(p[2:],np.uint8),2,gh,gw) if mode==2 else np.frombuffer(macro.inflate(p[2:],gw*gh),np.uint8).reshape(gh,gw)
        if np.max(r)>2:raise ValueError("rank")
        a=np.array([-p[0],0,p[1]],np.int32)[r]
        if shape==4:ribbon_paint(cur,cur,a,*spans(params,ww,hh),feather,True)
        elif shape==5:stencil_paint(cur,cur,macro._fovea_render(a,1,bw,bh,*params[:2]),stencil_alpha(params,bw,bh),feather,True)
        else:
            ex=macro._knots(bw,gw,params[0]);ey=macro._knots(bh,gh,params[1])
            u=np.interp(np.arange(bw)+.5,(ex[:-1]+ex[1:])*.5,np.arange(gw));v=np.interp(np.arange(bh)+.5,(ey[:-1]+ey[1:])*.5,np.arange(gh))
            ix=u.astype(np.int32);iy=v.astype(np.int32)
            fast.fovea_paint(cur,a,ix,iy,np.rint((u-ix)*256).astype(np.int32),np.rint((v-iy)*256).astype(np.int32),feather)
    return canvas if return_canvas else fast.rgb_out(canvas,*fast.color_tables())
