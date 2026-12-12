import dataclasses, time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
from numba import njit
from candidate7 import FastProxy
from candidate6 import clipped_sse, rate, serialized
from pbc3_types import BitWriter, PBC3Result
from grid_entropy import rank_order
from zero_range import encode as zero_encode
import pbc3_ops as ops

@njit(cache=True,nogil=True)
def histogram_energy(a):
    hist=np.zeros(511,np.int64);energy=np.int64(0);neg=0;pos=0
    clipped=np.empty(a.shape,np.int16)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            v=int(a[y,x]);q=max(-255,min(255,v));hist[q+255]+=1;energy+=v*v;neg=max(neg,-q);pos=max(pos,q);clipped[y,x]=q
    return hist[255-neg:256+pos],energy,neg,pos,clipped

@njit(cache=True,nogil=True)
def score_grid(a,hist,pal,lut,inv,neg,pos,k,step):
    s=np.int64(0);ranks=inv[lut]
    for j in range(len(hist)):
        d=j-neg-int(pal[lut[j]]);s+=hist[j]*d*d
    h,w=a.shape;freq=np.zeros((5,k),np.int64);count=0
    for y in range(0,h,step):
        for x in range(w):
            l=int(ranks[int(a[y,x-1])+neg]) if x else 0
            u=int(ranks[int(a[y-1,x])+neg]) if y else 0
            ul=int(ranks[int(a[y-1,x-1])+neg]) if y and x else 0
            p=min(l,u) if ul>=max(l,u) else max(l,u) if ul<=min(l,u) else l+u-ul
            c=min(4,abs(l-u)+abs(l-ul)+abs(u-ul));v=int(ranks[int(a[y,x])+neg]);freq[c,(v-p)&(k-1)]+=1;count+=1
    cost=0.
    for c in range(5):
        total=freq[c].sum()
        for j in range(k):
            n=freq[c,j]
            if n:cost+=n*np.log2(total/n)
    return s,cost*(h*w/count)

@lru_cache(maxsize=2048)
def palette_lut(mask,b,neg,pos,bias):
    pal=ops.palette_generator(mask,b,neg,pos,bias);_,inv=rank_order(pal)
    lut=ops.quantize_signed(np.arange(-neg,pos+1,dtype=np.int16),pal)
    return pal,lut,inv,len(pal).bit_length()-1

# Direct call avoids the original mutable module-level entropy hook.
encode_native=njit(nogil=True,cache=True)(zero_encode.py_func)

def encode_patch(p,cb):
    bw=BitWriter();bw.write(p['channel'],cb)
    for k in ('x','y','w','h'):bw.write(p[k],16)
    bw.write(0,1);bw.write(len(p['mask']),10)
    for v in p['mask']:bw.write(v,1)
    bw.write(p['neg'],8);bw.write(p['pos'],8);bw.write(p['max_bitcount'],4);bw.write(p['cell_size'],16)
    idx=p['indices'];b=p['bitcount'];coded=None
    if idx.size>=256 and b<=6:
        _,_,inv,_=palette_lut(tuple(p['mask']),p['max_bitcount'],p['neg'],p['pos'],True)
        coded=encode_native(np.ascontiguousarray(inv[idx]),b)
    use=coded is not None and len(coded)*8+24<idx.size*b
    bw.write(int(use),1)
    if use:bw.write(len(coded),24);FastProxy._write_grid(bw,coded,8)
    else:FastProxy._write_grid(bw,idx.ravel(),b)
    return bytes(bw.data),bw.acc,bw.nbits

def brush(c,x,y,w,h,t,v,cfg,lam,cells,bits,shortlist,cb):
    bits=tuple(sorted(set(bits+((4,5,6) if lam<24 else (4,5)))))
    if lam<24:cells=tuple(sorted(set(cells+(1,2))))
    r=t-v;best=None;bd=0;score=clipped_sse(t,v);cand=[];residual_image=None
    for cs in cells:
        if cs==1:small=r.astype(np.int16)
        else:
            if residual_image is None:
                rf=r.astype(np.float32);residual_image=Image.frombytes("F",(w,h),memoryview(rf))
            small=np.rint(np.asarray(residual_image.resize((ops.ceil_div(w,cs),ops.ceil_div(h,cs)),ops.RESAMPLE_FILTER,reducing_gap=ops.RESAMPLE_REDUCING_GAP))).astype(np.int16)
        scale=h*w/small.size
        hist,energy,neg,pos,a=histogram_energy(small);base=max(0,score-scale*float(energy))
        active=np.flatnonzero(hist).astype(np.int32)-neg
        mask=tuple(ops.mask_from_values(active,cfg.mask_size,neg,pos,cfg.positive_bias));n=small.size
        step=4 if n>=4096 and small.shape[0]>=16 else 1
        for b in bits:
            pal,lut,inv,bc=palette_lut(mask,b,neg,pos,cfg.positive_bias)
            s,ent=score_grid(a,hist,pal,lut,inv,neg,pos,1<<bc,step)
            proxy=base+scale*s+lam*(125+min(n*bc,ent*1.12+min(1<<bc,n)*5+32))
            cand.append((proxy,cs,a,neg,pos,mask,b,pal,lut,bc))
    for _,cs,small,neg,pos,mask,b,pal,lut,bc in sorted(cand,key=lambda a:a[0])[:shortlist]:
        idx=lut[small.astype(np.int32)+neg];z=pal[idx]
        d=ops.signed_resample(z,h,w).astype(np.int32);s=clipped_sse(t,v+d)
        if s>=score:continue
        p=dict(channel=c,x=x,y=y,w=w,h=h,cell_size=cs,indices=idx,palette_mode=0,palette=None,bitcount=bc,mask=mask,neg=neg,pos=pos,max_bitcount=b)
        serial=encode_patch(p,cb);s+=lam*(len(serial[0])*8+serial[2])
        if s<score:score=s;best=(p,serial);bd=d
    return best,bd

def channel(t,c,cfg,lam,cb,shortlist=(2,1)):
    h,w=t.shape;base=int(round(float(t.mean())));v=np.full((h,w),base,np.int32);ps=[];lam/= (1.,1.10,.83,1.)[c]
    p,d=brush(c,0,0,w,h,t,v,cfg,lam,(4,8,16),(3,4,5),shortlist[0],cb)
    first=p
    if p is not None:v+=d
    for y in range(0,h,2048):
        for x in range(0,w,2048):
            ph,pw=min(2048,h-y),min(2048,w-x);tt=t[y:y+ph,x:x+pw];vv=v[y:y+ph,x:x+pw]
            if clipped_sse(tt,vv)<=lam*110:continue
            p,d=brush(c,x,y,pw,ph,tt,vv,cfg,lam,(1,2,4,8),(2,3),shortlist[1],cb)
            if p is not None:ps.append(p);vv+=d
    return base,v,first,ps

class FastProxyExact(FastProxy):
    WORKERS=1
    SHORTLIST=(2,1)
    @classmethod
    def compress(cls,image,config=None,*,preview=True,**kwargs):
        start=time.perf_counter();i=(.4,.6,.8,.95).index(config.learned_filler_q);cap,lam=cls.SCHEDULE[i]
        cfg=dataclasses.replace(config,auto_downsample_max_pixels=cap,use_lzma=False);prep=cls.prepare(image,cfg);t=prep['target'];h,w,ch=t.shape
        if prep['warm_target'] is not None:raise ValueError('warmup unsupported')
        cb=max(1,(ch-1).bit_length());ds=prep['downsampled'];ow,oh=prep['original_w'],prep['original_h'];alpha=prep['has_alpha']
        layers=np.ascontiguousarray(t.transpose(2,0,1))
        if cls.WORKERS>1:
            with ThreadPoolExecutor(max_workers=cls.WORKERS) as pool:
                results=list(pool.map(lambda c:channel(layers[c],c,cfg,lam,cb,cls.SHORTLIST),range(ch)))
        else:results=[channel(layers[c],c,cfg,lam,cb,cls.SHORTLIST) for c in range(ch)]
        bases=[r[0] for r in results];ps=[r[2] for r in results if r[2] is not None]+[p for r in results for p in r[3]]
        bw=BitWriter();cls._write_header(bw,w,h,ow,oh,ds,cls.COLOR_SPACES[cfg.color_space],ch,cb,cfg.positive_bias,alpha,len(ps),bases)
        for _,(data,acc,nbits) in ps:
            if data:cls._write_grid(bw,np.frombuffer(data,np.uint8),8)
            if nbits:bw.write(acc,nbits)
        data=cls.MAGIC+bytes([16,0])+bw.finish()
        if preview or cfg.compute_final_mse:
            cv=np.stack([r[1] for r in results],axis=2);out=cls._output_resize(cls._canvas_to_image(cv,cfg.color_space,alpha),(ow,oh))
        else:out=None
        err=ops.final_mse(prep['orig_compare'],out) if cfg.compute_final_mse else None
        return PBC3Result(out,data,cfg,err,time.perf_counter()-start,len(data)*8,ow,oh,w,h,channels=ch)

class FastProxyParallel(FastProxyExact):
    WORKERS=3

class FastProxyShort(FastProxyExact):
    SHORTLIST=(1,1)

# Keep the exact integer filter and rounding. Avoid ndarray.tobytes() at the PIL boundary.
from PIL import Image
from exact_resize import weights,horizontal,vertical
from numba import prange, get_num_threads, set_num_threads

@njit(cache=True,parallel=True)
def horizontal_parallel(a,idx,coef):
    h,w,ch=a.shape;m=len(idx);out=np.empty((h,m,ch),np.uint8)
    for y in prange(h):
        for x in range(m):
            i0,i1,i2,i3=idx[x];c0,c1,c2,c3=coef[x]
            for c in range(ch):
                z=(np.int32(a[y,i0,c])*c0+np.int32(a[y,i1,c])*c1+np.int32(a[y,i2,c])*c2+np.int32(a[y,i3,c])*c3+np.int32(1<<21))>>22
                out[y,x,c]=min(255,max(0,z))
    return out

@njit(cache=True,parallel=True)
def vertical_parallel(a,idx,coef):
    h,w,ch=a.shape;m=len(idx);out=np.empty((m,w*ch),np.uint8);a=a.reshape(h,w*ch)
    for y in prange(m):
        i0,i1,i2,i3=idx[y];c0,c1,c2,c3=coef[y]
        for x in range(w*ch):
            z=(np.int32(a[i0,x])*c0+np.int32(a[i1,x])*c1+np.int32(a[i2,x])*c2+np.int32(a[i3,x])*c3+np.int32(1<<21))>>22
            out[y,x]=min(255,max(0,z))
    return out.reshape(m,w,ch)

class FastProxyPacked(FastProxyExact):
    @classmethod
    def _output_resize(cls,im,size):
        w,h=im.size;m,n=size
        if im.size==size or m<w or n<h or im.mode!='RGB':return super()._output_resize(im,size)
        a=np.asarray(im)
        if m!=w:a=horizontal(a,*weights(w,m))
        if n!=h:a=vertical(a,*weights(h,n))
        return Image.frombytes('RGB',(m,n),memoryview(a))

class FastProxyMulti(FastProxyPacked):
    WORKERS=3
    @classmethod
    def _output_resize(cls,im,size):
        w,h=im.size;m,n=size
        if im.size==size or m<w or n<h or im.mode!='RGB' or m*n<1000000:return super()._output_resize(im,size)
        a=np.asarray(im);old=get_num_threads()
        try:
            set_num_threads(min(3,old))
            if m!=w:a=horizontal_parallel(a,*weights(w,m))
            if n!=h:a=vertical_parallel(a,*weights(h,n))
        finally:set_num_threads(old)
        return Image.frombytes('RGB',(m,n),memoryview(a))
