import numpy as np
from numba import njit
import lzma
import grid_entropy as ge
import experiments as exp

_INV = np.array([0]+[(1<<24)//i for i in range(1,521)],np.int64)

@njit(cache=True,inline='always')
def _prob(g0,gn,c0,cn,prefix,ctx):
    prior=((g0[prefix]+1)*4096*_INV[gn[prefix]+2])>>24
    return min(4095,max(1,((c0[ctx,prefix]*4096+8*prior)*_INV[cn[ctx,prefix]+8])>>24))

@njit(cache=True,inline='always')
def _shift(out,at,low,cache,cache_size):
    low32=low&0xffffffff;carry=low>>32
    if low32<0xff000000 or carry!=0:
        out[at]=np.uint8((cache+carry)&255);at+=1
        for _ in range(cache_size-1):out[at]=np.uint8((255+carry)&255);at+=1
        cache=low32>>24;cache_size=0
    return at,(low32&0xffffff)<<8,cache,cache_size+1

@njit(cache=True)
def encode_grid(a,b):
    h,w=a.shape;k=1<<b;out=np.empty(h*w*b*12//8+1024,np.uint8);at=0
    low=np.int64(0);rng=np.int64(0xffffffff);cache=np.int64(0);cache_size=1
    g0=np.zeros(k,np.int32);gn=np.zeros(k,np.int32);c0=np.zeros((20,k),np.int32);cn=np.zeros((20,k),np.int32)
    for y in range(h):
        for x in range(w):
            l=int(a[y,x-1]) if x else 0;u=int(a[y-1,x]) if y else 0;ul=int(a[y-1,x-1]) if y and x else 0
            p,ctx=ge._context(l,u,ul,k);d=(int(a[y,x])-p)&(k-1);symbol=2*d if d<k//2 else 2*(k-d)-1;prefix=1
            for j in range(b-1,-1,-1):
                bit=(symbol>>j)&1;prob=_prob(g0,gn,c0,cn,prefix,ctx);bound=(rng>>12)*prob
                if bit:low+=bound;rng-=bound
                else:rng=bound
                while rng<0x1000000:
                    rng<<=8;at,low,cache,cache_size=_shift(out,at,low,cache,cache_size)
                ge._adapt(g0,gn,c0,cn,prefix,ctx,bit);prefix=2*prefix+bit
    for _ in range(5):at,low,cache,cache_size=_shift(out,at,low,cache,cache_size)
    return out[:at].copy()

@njit(cache=True)
def decode_grid(a,b,h,w):
    k=1<<b;out=np.empty((h,w),np.uint16);rng=np.int64(0xffffffff);code=np.int64(0);at=0
    for _ in range(5):code=((code<<8)|int(a[at]))&0xffffffff;at+=1
    g0=np.zeros(k,np.int32);gn=np.zeros(k,np.int32);c0=np.zeros((20,k),np.int32);cn=np.zeros((20,k),np.int32)
    for y in range(h):
        for x in range(w):
            l=int(out[y,x-1]) if x else 0;u=int(out[y-1,x]) if y else 0;ul=int(out[y-1,x-1]) if y and x else 0
            p,ctx=ge._context(l,u,ul,k);prefix=1;symbol=0
            for _ in range(b):
                prob=_prob(g0,gn,c0,cn,prefix,ctx);bound=(rng>>12)*prob;bit=int(code>=bound)
                if bit:code-=bound;rng-=bound
                else:rng=bound
                while rng<0x1000000:
                    if at>=len(a):raise ValueError('truncated range-coded grid')
                    code=((code<<8)|int(a[at]))&0xffffffff;at+=1;rng<<=8
                ge._adapt(g0,gn,c0,cn,prefix,ctx,bit);prefix=2*prefix+bit;symbol=2*symbol+bit
            d=symbol//2 if symbol%2==0 else -(symbol+1)//2
            out[y,x]=(p+d)&(k-1)
    return out

class Range(ge.EntropyFast):
    VERSION=7
    @classmethod
    def _write_patch(cls,*args,**kwargs):
        old=ge.encode_grid;ge.encode_grid=encode_grid
        try:return super()._write_patch(*args,**kwargs)
        finally:ge.encode_grid=old
    @classmethod
    def _read_patch(cls,*args,**kwargs):
        old=ge.decode_grid;ge.decode_grid=decode_grid
        try:return super()._read_patch(*args,**kwargs)
        finally:ge.decode_grid=old

class RangeLZ(Range):
    _LZMA_FILTERS=[{'id':lzma.FILTER_LZMA2,'preset':0}]

for name,base,cap,depth,fraction,shift,kind in [
 ('range250',Range,250000,200,1.,0.,'C'),('range500',Range,500000,200,1.,0.,'C'),('range650fit',Range,650000,200,.8,-.05,'CB'),('range500fit',Range,500000,128,.65,-.05,'CB'),('range250lz',RangeLZ,250000,200,1.,0.,'C'),('range500lz',RangeLZ,500000,200,1.,0.,'C'),('range650fitlz',RangeLZ,650000,200,.8,-.05,'CB'),('range500fitlz',RangeLZ,500000,128,.65,-.05,'CB')]:
    exp.CLASSES[name]=type(name,(base,),dict(CAP=cap,DEPTH=depth,FRACTION=fraction,QSHIFT=shift,KIND=kind))

if __name__=='__main__':
    import time
    rng=np.random.default_rng(42)
    for b in range(1,7):
        for h,w in [(1,1),(3,7),(100,100),(128,512)]:
            for x in [rng.integers(0,1<<b,(h,w),dtype=np.uint16),np.zeros((h,w),np.uint16)]:
                a=encode_grid(x,b);assert np.array_equal(x,decode_grid(a,b,h,w))
    print('48 byte range coder tests passed')
    x=rng.integers(0,32,(400,400),dtype=np.uint16)
    for e,d in [(ge.encode_grid,ge.decode_grid),(encode_grid,decode_grid)]:
        a=e(x,5);d(a,5,*x.shape);t=time.perf_counter();a=e(x,5);t1=time.perf_counter();d(a,5,*x.shape);t2=time.perf_counter();print(len(a),round((t1-t)*1000,2),round((t2-t1)*1000,2))
