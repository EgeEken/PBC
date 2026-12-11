import dataclasses
import numpy as np
from numba import njit
import experiments as exp
import pbc3_ops as ops
from fast_search import Fast
from variants import VectorPBC3

@njit(cache=True)
def lloyd(small,b):
    n=1<<b; hist=np.zeros(511,np.int64)
    for v in small.ravel():hist[min(255,max(-255,int(v)))+255]+=1
    cumulative=np.cumsum(hist); total=cumulative[-1]; pal=np.zeros(n,np.int16)
    for i in range(n):
        q=(i+0.5)*total/n; pal[i]=np.searchsorted(cumulative,q)-255
    for _ in range(8):
        counts=np.zeros(n,np.int64); sums=np.zeros(n,np.int64); j=0
        for i in range(511):
            v=i-255
            while j+1<n and abs(v-int(pal[j+1]))<=abs(v-int(pal[j])):j+=1
            counts[j]+=hist[i];sums[j]+=hist[i]*v
        for i in range(n):
            if counts[i]:pal[i]=round(sums[i]/counts[i])
    return pal

original_make=ops.make_patch
original_bits=ops.patch_bits_for

def patch_bits(p,cb):
    if p.get('palette_mode')==1:return cb+64+1+4+9*len(p['palette'])+16+p['indices'].size*p['bitcount']
    return original_bits(p,cb)

def make_patch(channel,x,y,w,h,cell_size,residual,config,max_bitcount):
    p,v=original_make(channel,x,y,w,h,cell_size,residual,config,max_bitcount)
    b=p['bitcount'];n=p['indices'].size
    if n<64 or b>6:return p,v
    small=ops.signed_resample_cells(residual,cell_size); clipped=np.clip(small,-255,255)
    pal=lloyd(np.ascontiguousarray(clipped),b);idx=ops.quantize_signed(clipped,pal);vals=pal[idx]
    q=dict(p,palette_mode=1,palette=pal,indices=idx)
    before=residual-ops.signed_resample(v,h,w).astype(np.int32);after=residual-ops.signed_resample(vals,h,w).astype(np.int32)
    gain=float(np.sum(before.astype(np.int64)**2)-np.sum(after.astype(np.int64)**2))
    overhead=patch_bits(q,2)-original_bits(p,2)
    if gain>max(0,overhead)*max(1.,5*(1-config.learned_filler_q)):return q,vals
    return p,v

class Palette(Fast):
    VERSION=5
    CAP=500000;DEPTH=200;FRACTION=.75;QSHIFT=-.05
    @classmethod
    def compress_stream(cls,image,config=None,**kwargs):
        old,oldb=ops.make_patch,ops.patch_bits_for;ops.make_patch,ops.patch_bits_for=make_patch,patch_bits
        try:yield from super().compress_stream(image,config,**kwargs)
        finally:ops.make_patch,ops.patch_bits_for=old,oldb
    @classmethod
    def _write_patch(cls,bw,p,cb):
        if p.get('palette_mode')!=1:return super()._write_patch(bw,p,cb)
        bw.write(p['channel'],cb)
        for k in ('x','y','w','h'):bw.write(p[k],16)
        bw.write(1,1);bw.write(p['bitcount'],4)
        for v in p['palette']:bw.write(int(v)+255,9)
        bw.write(p['cell_size'],16);cls._write_grid(bw,p['indices'].ravel(),p['bitcount'])
    @classmethod
    def _read_patch(cls,br,cb,positive_bias=True):
        c=br.read(cb);x,y,w,h=[br.read(16) for _ in range(4)];mode=br.read(1)
        if mode:
            b=br.read(4);pal=np.array([br.read(9)-255 for _ in range(1<<b)],dtype=np.int16)
        else:
            mask=[br.read(1) for _ in range(br.read(10))];neg,pos,mb=br.read(8),br.read(8),br.read(4)
            b=ops.resolve_palette_bitcount(mask,mb,neg,pos,positive_bias);pal=ops.palette_generator(mask,mb,neg,pos,positive_bias)
        cs=br.read(16);gh,gw=ops.ceil_div(h,cs),ops.ceil_div(w,cs);idx=cls._read_grid(br,gh*gw,b).reshape(gh,gw)
        return c,x,y,w,h,cs,pal[idx],b
    @classmethod
    def _decode_to_canvas(cls,data,max_patches=None):
        return VectorPBC3._decode_to_canvas.__func__(cls,data,max_patches)

exp.CLASSES['pal500']=Palette
exp.CLASSES['pal250']=type('Pal250',(Palette,),dict(CAP=250000,FRACTION=1.,QSHIFT=0.))
