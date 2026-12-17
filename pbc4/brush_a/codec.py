"""Experimental PBC4-A: sparse, feathered native-resolution painting."""
import math
import struct
import zlib
from functools import lru_cache

import numpy as np
from numba import njit
from PIL import Image

HDR = struct.Struct("<4sHHHHBI")
REC = struct.Struct("<HHHBBBB")
FRAME = struct.Struct("<I")
MAX_PIXELS = 64_000_000
GRIDS = (1, 2, 3, 4, 6, 8, 12, 16)
QW = 1024
MAGIC = b"P4A1"


def _planes(rgb):
    r,g,b = np.moveaxis(rgb.astype(np.int16),-1,0)
    co=r-b
    t=b+(co>>1)
    cg=g-t
    return np.stack((t+(cg>>1),co,cg),axis=-1)


def _rgb(p):
    y,co,cg=np.moveaxis(p.astype(np.int16),-1,0)
    t=y-(cg>>1)
    b=t-(co>>1)
    return np.stack((b+co,cg+t,b),axis=-1)


def _base_bytes(rgb, bw, bh, q):
    a=np.asarray(Image.fromarray(rgb).resize((bw,bh),Image.Resampling.BOX))
    p=_planes(a)
    step=np.array([q,q*2,q*2],np.int16)
    p=np.clip(np.rint(p/step),-128,127).astype(np.int16)
    # Reversible modulo-256 prediction, separate planes for entropy.
    p=(p+128).astype(np.uint8).transpose(2,0,1).copy()
    pred=p.copy()
    pred[:,:,1:]-=p[:,:,:-1]
    pred[:,1:,0]-=p[:,:-1,0]
    return zlib.compress(pred.tobytes(),6)


def _unbase(payload,w,h,bw,bh,q):
    p=np.frombuffer(_inflate(payload,3*bw*bh),np.uint8).reshape((3,bh,bw)).copy()
    p[:,:,0]=np.cumsum(p[:,:,0],axis=1,dtype=np.uint8)
    p=np.cumsum(p,axis=2,dtype=np.uint8)
    p=(p.transpose(1,2,0).astype(np.int16)-128)*np.array([q,q*2,q*2],np.int16)
    small=np.clip(_rgb(p),0,255).astype(np.uint8)
    return np.array(Image.fromarray(small).resize((w,h),Image.Resampling.BICUBIC))


def _inflate(data, size):
    d=zlib.decompressobj()
    raw=d.decompress(data,size+1)
    if len(raw)!=size or d.unconsumed_tail or not d.eof or d.unused_data:
        raise ValueError("invalid compressed payload")
    return raw


def make_base(rgb, target, fraction=.45, max_dim=512):
    h,w=rgb.shape[:2]
    cap=max(12, int(target*fraction)-HDR.size)
    # Compact grid chosen by actual bytes, precision independent of grid spacing.
    # Limit only initialization, never the refinement canvas.
    hi=min(max_dim, max(h,w))
    lo=1
    best=None
    seen={}
    while lo<=hi:
        long=(lo+hi)//2
        bw=max(1,round(w*long/max(w,h)))
        bh=max(1,round(h*long/max(w,h)))
        q=2
        payload=_base_bytes(rgb,bw,bh,q)
        seen[long]=(payload,bw,bh,q)
        if len(payload)<=cap:
            best=seen[long];lo=long+1
        else:hi=long-1
    if best is None:
        best=(_base_bytes(rgb,1,1,2),1,1,2)
    payload,bw,bh,q=best
    head=HDR.pack(MAGIC,w,h,bw,bh,q,len(payload))
    return head+payload,_unbase(payload,w,h,bw,bh,q),(bw,bh)


@lru_cache(maxsize=80)
def kernel(size, shape, grid):
    """Fixed integer interpolation weights, compact support, and offline fit matrix."""
    if shape==0 or shape==9:
        # Flat-top feathered square, or terminal native sampling brush.
        rad=size/2
        extent=int(math.ceil(rad))
        xx,yy=np.meshgrid(np.arange(-extent,extent,dtype=np.float64)+.5,np.arange(-extent,extent,dtype=np.float64)+.5)
        u,v=xx/rad,yy/rad
        edge=np.maximum(np.abs(u),np.abs(v))
        if shape==9:
            mask=(edge<=1).astype(float)
        else:
            t=np.clip((1-edge)/.32,0,1)
            mask=t*t*(3-2*t)
    else:
        # Elliptical masks, 2:1, four orientations; shape 5..8 is narrower.
        rad=size/2
        thin=2 if shape<=4 else 3
        ang=(shape-1)%4*np.pi/4
        extent=int(math.ceil(rad))
        xx,yy=np.meshgrid(np.arange(-extent,extent,dtype=np.float64)+.5,np.arange(-extent,extent,dtype=np.float64)+.5)
        u=(xx*np.cos(ang)+yy*np.sin(ang))/rad
        v=(-xx*np.sin(ang)+yy*np.cos(ang))*thin/rad
        edge=np.sqrt(u*u+v*v)
        t=np.clip((1-edge)/.48,0,1)
        mask=t*t*(3-2*t)
    keep=mask>0
    dy,dx=np.nonzero(keep)
    weights=mask[keep]
    # Sample-grid centers lie at cell centers, not on the zero-mask boundary.
    u=np.clip((u[keep]+1)*grid/2-.5,0,grid-1)
    v=np.clip((v[keep]+1)*grid/2-.5,0,grid-1)
    j=u.astype(np.int16);i=v.astype(np.int16)
    j2=np.minimum(j+1,grid-1);i2=np.minimum(i+1,grid-1)
    a=u-j;b=v-i
    idx=np.stack((i*grid+j,i*grid+j2,i2*grid+j,i2*grid+j2),1).astype(np.int16)
    wt=np.rint(QW*weights[:,None]*np.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),1)).astype(np.int16)
    active=wt.sum(1)>0
    dx=(dx[active]-extent).astype(np.int16);dy=(dy[active]-extent).astype(np.int16)
    idx=idx[active];wt=wt[active]
    return dx,dy,idx,wt


@lru_cache(maxsize=80)
def fit_matrix(size,shape,grid):
    dx,dy,idx,wt=kernel(size,shape,grid)
    gram=_gram(idx,wt,grid*grid)
    # A small area-scaled damping term suppresses unstable edge-node overshoot.
    diag=max(0.01,len(dx)/(grid*grid)*.015)
    inv=np.linalg.inv(gram+np.eye(grid*grid)*diag)
    return inv


@njit(cache=True)
def _gram(ix,ww,n):
    g=np.zeros((n,n),np.float64)
    for k in range(len(ix)):
        for i in range(4):
            wi=ww[k,i]/QW
            if wi:
                for j in range(4):
                    g[ix[k,i],ix[k,j]]+=wi*ww[k,j]/QW
    return g


@njit(cache=True)
def project(src, canvas, x,y, dx,dy,ix,ww,n):
    h,w=src.shape[:2]
    rhs=np.zeros((n,3),np.float64)
    for k in range(len(dx)):
        px=min(w-1,max(0,x+dx[k]));py=min(h-1,max(0,y+dy[k]))
        for j in range(4):
            z=ww[k,j]/QW
            if z:
                m=ix[k,j]
                for c in range(3):
                    rhs[m,c]+=z*(np.int32(src[py,px,c])-canvas[py,px,c])
    return rhs


@njit(cache=True)
def paint(canvas, x,y,dx,dy,ix,ww,coeff):
    h,w=canvas.shape[:2]
    for k in range(len(dx)):
        px=x+dx[k];py=y+dy[k]
        if px<0 or px>=w or py<0 or py>=h: continue
        for c in range(3):
            s=0
            for j in range(4):
                s+=np.int32(ww[k,j])*coeff[ix[k,j],c]
            delta=(s+QW//2)//QW
            canvas[py,px,c]=min(255,max(0,np.int32(canvas[py,px,c])+delta))


@njit(cache=True)
def evaluate(src,canvas,x,y,dx,dy,ix,ww,coeff):
    h,w=canvas.shape[:2]
    gain=0.
    for k in range(len(dx)):
        px=x+dx[k];py=y+dy[k]
        if px<0 or px>=w or py<0 or py>=h: continue
        for c in range(3):
            s=0
            for j in range(4):
                s+=np.int32(ww[k,j])*coeff[ix[k,j],c]
            delta=(s+QW//2)//QW
            before=np.int32(src[py,px,c])-canvas[py,px,c]
            after=np.int32(src[py,px,c])-min(255,max(0,np.int32(canvas[py,px,c])+delta))
            gain+=before*before-after*after
    return gain


def _fit(src,canvas,x,y,size,shape,grid,q,lum_only=False):
    dx,dy,ix,ww=kernel(size,shape,grid)
    inv=fit_matrix(size,shape,grid)
    rhs=project(src,canvas,x,y,dx,dy,ix,ww,grid*grid)
    coeff=np.clip(np.rint(inv@rhs),-255,255).astype(np.int16)
    p=_planes(coeff.reshape(grid,grid,3)).reshape(-1,3)
    steps=np.array([q,q*2,q*2],np.int16)
    levels=np.clip(np.rint(p/steps),-127,127).astype(np.int8)
    if lum_only:
        levels[:,1:]=0
    mask=sum(1<<c for c in range(3) if np.any(levels[:,c]))
    if not mask:return None,0,0
    recon=_rgb(levels.astype(np.int16)*steps)
    gain=evaluate(src,canvas,x,y,dx,dy,ix,ww,recon)
    if gain<=0:return None,gain,0
    raw=REC.pack(x,y,size,shape,GRIDS.index(grid),q,mask)+levels[:,[c for c in range(3) if mask>>c&1]].T.tobytes()
    return (raw,recon,(dx,dy,ix,ww)),gain,mask


@njit(cache=True)
def _features(src,canvas,x,y,size):
    h,w=src.shape[:2]
    span=size/2
    ss=0.; s=0.; sa=0.; ggx=0.;ggy=0.;gxy=0.;hf=0.;grad=0.;resx=0.;resy=0.;chroma=0.
    # Native pixel samples, distributed over the brush's full footprint.
    for j in range(8):
        py=min(h-1,max(0,int(y-span+(j+.5)*size/8)))
        for i in range(8):
            px=min(w-1,max(0,int(x-span+(i+.5)*size/8)))
            r=np.int32(src[py,px,0])-canvas[py,px,0]
            g=np.int32(src[py,px,1])-canvas[py,px,1]
            b=np.int32(src[py,px,2])-canvas[py,px,2]
            e=(r+2*g+b)*.25
            ss+=(r*r+g*g+b*b)/3
            s+=e;sa+=abs(e)
            chroma+=abs(r-b)+abs(g-(r+b)*.5)
            xm=max(0,px-1);xp=min(w-1,px+1);ym=max(0,py-1);yp=min(h-1,py+1)
            gx=float(np.int32(src[py,xp,1])-np.int32(src[py,xm,1]))
            gy=float(np.int32(src[yp,px,1])-np.int32(src[ym,px,1]))
            ggx+=gx*gx;ggy+=gy*gy;gxy+=gx*gy
            grad+=abs(gx)+abs(gy)
            hfm=float(np.int32(src[py,xp,1])+np.int32(src[py,xm,1])+np.int32(src[yp,px,1])+np.int32(src[ym,px,1])-4*np.int32(src[py,px,1]))
            hf+=abs(hfm)
            ex=np.int32(src[py,xp,1])-canvas[py,xp,1]-(np.int32(src[py,xm,1])-canvas[py,xm,1])
            ey=np.int32(src[yp,px,1])-canvas[yp,px,1]-(np.int32(src[ym,px,1])-canvas[ym,px,1])
            resx+=abs(ex);resy+=abs(ey)
    coh=math.sqrt((ggx-ggy)**2+4*gxy*gxy)/(ggx+ggy+1e-6)
    theta=(.5*math.atan2(2*gxy,ggx-ggy)+math.pi/2)%math.pi
    return np.array([ss/64,abs(s)/64,sa/64,grad/64,hf/64,coh,theta,(resx+resy)/64,chroma/64],np.float64)


@njit(cache=True)
def scan(src,canvas,coords):
    out=np.empty((len(coords),9),np.float64)
    for i in range(len(coords)):
        x,y,size=coords[i]
        out[i]=_features(src,canvas,x,y,size)
    return out


def _coords(w,h,sizes):
    out=[]
    for s in sizes:
        stride=max(4,s//2)
        xx=np.arange(stride//2,w,stride,dtype=np.int32)
        yy=np.arange(stride//2,h,stride,dtype=np.int32)
        if xx.size==0:xx=np.array([w//2],np.int32)
        if yy.size==0:yy=np.array([h//2],np.int32)
        X,Y=np.meshgrid(xx,yy)
        out.append(np.stack((X.ravel(),Y.ravel(),np.full(X.size,s,np.int32)),1))
    return np.concatenate(out)


def proposals(coords,feats,variant,bpp):
    mse,mean,mae,grad,hf,coh,theta,resgrad,chroma=feats.T
    size=coords[:,2]
    grid=np.full(len(coords),4,np.int32)
    smooth=(mean/(mae+1e-3)>.70)&(resgrad<6)
    grid[smooth]=2
    # More actual source information per stamp as the budget grows.
    grid[(~smooth)&(resgrad>7)&(size>=16)&(bpp>.025)]=6
    grid[(~smooth)&(size<=16)&(bpp>.15)]=8
    grid=np.minimum(grid,size)
    shape=np.zeros(len(coords),np.int32)
    if variant in ("ellipse","focus","luma","hybrid","guided"):
        oriented=(coh>.40)&(grad>3)&(~smooth)
        shape[oriented]=1+(np.rint(theta[oriented]/(math.pi/4)).astype(np.int32)%4)
        # narrow brush for strongly coherent edges, but never invent detail.
        if variant in ("focus","hybrid","guided"):
            narrow=oriented&(coh>.86)&(grad>12)
            shape[narrow]+=4
    if variant=="splat":
        grid=np.where(smooth,1,3).astype(np.int32)
    if variant=="hybrid" and bpp>.20:
        dense=(size<=8)&(~smooth)
        shape[dense]=9;grid[dense]=size[dense]
    lum_only=np.zeros(len(coords),bool)
    if variant=="luma":
        lum_only=(chroma<.8*mae+3)&(~smooth)
    area=size.astype(np.float64)**2*np.where(shape==0,.82,np.where(shape<=4,.33,.23))
    area[shape==9]=size[shape==9]**2
    # Rate-aware score: smooth residual energy is inexpensive to represent.
    predictable=.25+.75*np.clip(mean/(mae+1e-3),0,1)
    # For fine structures with opposite residual signs, allow more grid detail.
    predictable=np.maximum(predictable,np.clip(resgrad/(mae+3),0,.8))
    est_cost=10+grid*grid*np.where(lum_only,.75,1.8)
    score=mse*area*predictable/est_cost
    if variant in ("focus","luma","hybrid","guided"):
        # Higher priority to coherent source edges and missing native detail,
        # not texture alone; blurry/background regions are not artificially sharpened.
        sharp=(grad/(grad+8))*(.35+.65*coh)
        missing=np.clip(resgrad/(grad+5),0,1.5)
        score*=.62+1.15*sharp+.35*missing
    return score,shape,grid,lum_only


def _record_bytes(records):
    raw=b"".join(records)
    comp=zlib.compress(raw,1)
    return FRAME.pack(len(raw))+FRAME.pack(len(comp))+comp


def encode(rgb,target,variant="focus",fraction=.45,model=None,stats=None):
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError("expected RGB8")
    h,w=rgb.shape[:2]
    if not (1<=w*h<=MAX_PIXELS and max(w,h)<=65535 and target>=HDR.size+12):
        raise ValueError("invalid dimensions or target")
    base,canvas,bsize=make_base(rgb,target,1.0 if variant=="base" else fraction)
    if stats is not None:stats.update(base_bytes=len(base),base_w=bsize[0],base_h=bsize[1],brushes=0,paint_pixels=0)
    if variant=="base" or len(base)>=target:return base
    canvas=canvas.astype(np.int16)
    bpp=8*target/(w*h)
    # Scale range adapts to native size and available byte budget.
    pitch=max(w/bsize[0],h/bsize[1])
    top=int(2**round(math.log2(max(16,min(256,pitch*4)))))
    low=8 if bpp>.12 else 16 if bpp>.018 else 32
    low=min(low,top)
    sizes=[2**i for i in range(int(math.log2(low)),int(math.log2(top))+1)]
    coords=_coords(w,h,sizes)
    chunks=[base]
    spent=len(base)
    group=[]
    group_raw=0
    accepted=0
    attempts=0
    paint_pixels=0
    count_by_shape={}
    # Dynamic, batched image-space painting. Re-score once per round, no
    # candidate-by-candidate exhaustive residual search.
    rounds=5 if bpp<.15 else 7
    patch_budget=max(1,target-spent)
    per_round=max(24,int(patch_budget/(45*rounds)*1.8))
    used=np.zeros((max(1,(h+15)//16),max(1,(w+15)//16)),np.uint8)
    stop=False
    q=8 if bpp<.006 else 6 if bpp<.03 else 4 if bpp<.2 else 2
    if variant=="splat":q=max(q,5)
    for rnd in range(rounds):
        feats=scan(rgb,canvas,coords)
        score,shapes,grids,lum=proposals(coords,feats,variant,bpp)
        if model is not None:
            score=model(coords,feats,shapes,grids,lum,bpp)
        order=np.argsort(score)[::-1]
        used.fill(0)
        chosen=0
        for i in order:
            if chosen>=per_round or attempts>max(1000,patch_budget//8*4):break
            if score[i]<=0:break
            x,y,size=map(int,coords[i]);shape=int(shapes[i]);grid=int(grids[i])
            # Avoid redundant heavy overlap in a round; remaining regions are revisited.
            radius=max(4,size//4)
            xa=max(0,(x-radius)//16);xb=min(used.shape[1],(x+radius)//16+1)
            ya=max(0,(y-radius)//16);yb=min(used.shape[0],(y+radius)//16+1)
            if np.any(used[ya:yb,xa:xb]):continue
            attempts+=1
            r,gain,mask=_fit(rgb,canvas,x,y,size,shape,grid,q,bool(lum[i]))
            if r is None:continue
            raw,coeff,(dx,dy,ix,ww)=r
            # Reject very small corrections relative to their approximate coded cost.
            if gain < len(raw)*2:continue
            group.append(raw);group_raw+=len(raw)
            if len(group)>=24 or group_raw>=1500:
                packet=_record_bytes(group)
                if spent+len(packet)>target:
                    # Choose actual longest fitting prefix, not an estimated byte count.
                    for k in range(len(group)-1,0,-1):
                        packet=_record_bytes(group[:k])
                        if spent+len(packet)<=target:
                            chunks.append(packet);spent+=len(packet)
                            break
                    stop=True
                    break
                chunks.append(packet);spent+=len(packet)
                group=[];group_raw=0
                if spent>=target-20:
                    stop=True;break
            paint(canvas,x,y,dx,dy,ix,ww,coeff)
            paint_pixels+=len(dx)
            count_by_shape[shape]=count_by_shape.get(shape,0)+1
            used[ya:yb,xa:xb]=1
            accepted+=1;chosen+=1
        if stop:break
        if chosen==0:break
    if group and not stop:
        for k in range(len(group),0,-1):
            packet=_record_bytes(group[:k])
            if spent+len(packet)<=target:
                chunks.append(packet);spent+=len(packet)
                break
    if stats is not None:stats.update(brushes=accepted,paint_pixels=paint_pixels,attempts=attempts,shapes=count_by_shape)
    return b"".join(chunks)


def decode(stream, prefix=False):
    if len(stream)<HDR.size:raise ValueError("truncated header")
    magic,w,h,bw,bh,q,n=HDR.unpack_from(stream)
    if magic!=MAGIC or not (1<=w*h<=MAX_PIXELS and 1<=bw<=w and 1<=bh<=h and 1<=q<=32 and HDR.size+n<=len(stream)):
        raise ValueError("invalid header")
    canvas=_unbase(stream[HDR.size:HDR.size+n],w,h,bw,bh,q).astype(np.int16)
    offset=HDR.size+n
    work=0
    while offset<len(stream):
        if len(stream)-offset<8:
            if prefix:break
            raise ValueError("truncated frame")
        raw_n,comp_n=struct.unpack_from("<II",stream,offset);offset+=8
        if not (1<=raw_n<=65536 and 1<=comp_n<=65536):raise ValueError("invalid frame size")
        if offset+comp_n>len(stream):
            if prefix:break
            raise ValueError("truncated frame")
        raw=_inflate(stream[offset:offset+comp_n],raw_n);offset+=comp_n
        i=0
        while i<len(raw):
            if len(raw)-i<REC.size:raise ValueError("truncated record")
            x,y,size,shape,gid,q,mask=REC.unpack_from(raw,i);i+=REC.size
            if not (x<w and y<h and size in (2,4,8,16,32,64,128,256) and 0<=shape<=9 and gid<len(GRIDS) and 1<=q<=32 and 1<=mask<=7):
                raise ValueError("invalid record")
            grid=GRIDS[gid]
            if grid>size:raise ValueError("invalid grid")
            m=grid*grid;nc=mask.bit_count()
            if i+m*nc>len(raw):raise ValueError("truncated levels")
            levels=np.zeros((m,3),np.int16)
            levels[:,[c for c in range(3) if mask>>c&1]]=np.frombuffer(raw[i:i+m*nc],np.int8).reshape(nc,m).T
            i+=m*nc
            coeff=_rgb(levels*np.array([q,q*2,q*2],np.int16))
            dx,dy,ix,ww=kernel(size,shape,grid)
            work+=len(dx)
            if work>max(4_000_000,w*h*80):raise ValueError("excessive brush work")
            paint(canvas,x,y,dx,dy,ix,ww,coeff)
    return canvas.astype(np.uint8)


def record_counts(stream):
    _,_,_,_,_,_,n=HDR.unpack_from(stream)
    i=HDR.size+n
    nbrush=0
    while i<len(stream):
        r,c=struct.unpack_from("<II",stream,i);i+=8
        raw=_inflate(stream[i:i+c],r);i+=c
        j=0
        while j<len(raw):
            _,_,_,_,g,_,m=REC.unpack_from(raw,j)
            j+=REC.size+GRIDS[g]**2*m.bit_count()
            nbrush+=1
    return nbrush
