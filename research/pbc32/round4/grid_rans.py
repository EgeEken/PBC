import numpy as np
from numba import njit
import grid_entropy as ge
import grid_range as gr
import experiments as exp

SCALE=10
TOTAL=1<<SCALE
LOW=1<<23

@njit(cache=True)
def _symbols(a,b,nctx):
    h,w=a.shape;k=1<<b;hist=np.zeros((nctx,k),np.int64);sym=np.empty(h*w,np.uint16);ctxs=np.empty(h*w,np.uint8);i=0
    for y in range(h):
        for x in range(w):
            l=int(a[y,x-1]) if x else 0;u=int(a[y-1,x]) if y else 0;ul=int(a[y-1,x-1]) if y and x else 0
            p,ctx=ge._context(l,u,ul,k)
            if nctx==5:ctx//=4
            d=(int(a[y,x])-p)&(k-1);s=2*d if d<k//2 else 2*(k-d)-1
            sym[i]=s;ctxs[i]=ctx;hist[ctx,s]+=1;i+=1
    return sym,ctxs,hist

@njit(cache=True)
def _normalize(hist):
    f=np.zeros(hist.shape,np.int64);nctx,k=hist.shape
    for c in range(nctx):
        n=hist[c].sum()
        if n==0:f[c,0]=TOTAL;continue
        for s in range(k):
            if hist[c,s]:f[c,s]=max(1,hist[c,s]*TOTAL//n)
        delta=TOTAL-f[c].sum();s=np.argmax(f[c]);f[c,s]+=delta
        if f[c,s]<1:raise ValueError('frequency normalization failed')
    return f

@njit(cache=True)
def _cum(f):
    out=np.empty_like(f)
    for i in range(f.shape[0]):
        t=0
        for j in range(f.shape[1]):out[i,j]=t;t+=f[i,j]
    return out

@njit(cache=True)
def _encode(sym,ctx,f,cum):
    out=np.empty(len(sym)*2+32,np.uint8);at=0;state=np.int64(LOW)
    for i in range(len(sym)-1,-1,-1):
        s=int(sym[i]);c=int(ctx[i]);freq=f[c,s];start=cum[c,s];limit=((LOW>>SCALE)<<8)*freq
        while state>=limit:out[at]=state&255;at+=1;state>>=8
        state=((state//freq)<<SCALE)+(state%freq)+start
    for i in range(4):out[at]=(state>>(8*i))&255;at+=1
    return out[:at][::-1].copy()

@njit(cache=True)
def _decode(a,b,h,w,f,cum):
    nctx,k=f.shape;lookup=np.empty((nctx,TOTAL),np.uint16)
    for c in range(nctx):
        for s in range(k):
            for i in range(cum[c,s],cum[c,s]+f[c,s]):lookup[c,i]=s
    if len(a)<4:raise ValueError('truncated rANS state')
    state=np.int64(0);at=4
    for i in range(4):state=(state<<8)|int(a[i])
    out=np.empty((h,w),np.uint16)
    for y in range(h):
        for x in range(w):
            l=int(out[y,x-1]) if x else 0;u=int(out[y-1,x]) if y else 0;ul=int(out[y-1,x-1]) if y and x else 0
            p,c=ge._context(l,u,ul,k)
            if nctx==5:c//=4
            slot=state&(TOTAL-1);s=int(lookup[c,slot]);state=f[c,s]*(state>>SCALE)+slot-cum[c,s]
            while state<LOW:
                if at>=len(a):raise ValueError('truncated rANS grid')
                state=(state<<8)|int(a[at]);at+=1
            d=s//2 if s%2==0 else -(s+1)//2;out[y,x]=(p+d)&(k-1)
    if at!=len(a) or state!=LOW:raise ValueError('invalid rANS termination')
    return out

def encode_grid(a,b):
    if a.size<4096:return np.concatenate((np.array([0],np.uint8),gr.encode_grid(a,b)))
    nctx=20 if a.size>=32768 else 5
    sym,ctx,hist=_symbols(a,b,nctx);f=_normalize(hist);cum=_cum(f);coded=_encode(sym,ctx,f,cum)
    hdr=np.ascontiguousarray(f[:,:-1],dtype='>u2').view(np.uint8).ravel()
    return np.concatenate((np.array([nctx],np.uint8),hdr,coded))

def decode_grid(a,b,h,w):
    nctx=int(a[0]);k=1<<b
    if nctx==0:return gr.decode_grid(a[1:],b,h,w)
    if nctx not in (5,20):raise ValueError('invalid rANS context count')
    n=2*nctx*(k-1)
    if len(a)<1+n+4:raise ValueError('truncated rANS frequency table')
    f=np.empty((nctx,k),np.int64);f[:,:-1]=a[1:1+n].view('>u2').reshape(nctx,k-1);f[:,-1]=TOTAL-f[:,:-1].sum(axis=1)
    if np.any(f<0):raise ValueError('invalid rANS frequencies')
    return _decode(a[1+n:],b,h,w,f,_cum(f))

class Rans(ge.EntropyFast):
    VERSION=8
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

for name,cap,depth,fraction,shift,kind in [
 ('rans250',250000,200,1.,0.,'C'),('rans500',500000,200,1.,0.,'C'),('rans650fit',650000,200,.8,-.05,'CB'),('rans500fit',500000,128,.65,-.05,'CB')]:
    exp.CLASSES[name]=type(name,(Rans,),dict(CAP=cap,DEPTH=depth,FRACTION=fraction,QSHIFT=shift,KIND=kind))

if __name__=='__main__':
    import time
    rng=np.random.default_rng(42)
    for b in range(1,7):
        for h,w in [(1,1),(3,7),(100,100),(128,512)]:
            for x in [rng.integers(0,1<<b,(h,w),dtype=np.uint16),np.zeros((h,w),np.uint16)]:
                a=encode_grid(x,b);assert np.array_equal(x,decode_grid(a,b,h,w))
    print('48 hybrid rANS tests passed')
    x=rng.integers(0,32,(400,400),dtype=np.uint16)
    for e,d in [(gr.encode_grid,gr.decode_grid),(encode_grid,decode_grid)]:
        a=e(x,5);d(a,5,*x.shape);t=time.perf_counter();a=e(x,5);t1=time.perf_counter();d(a,5,*x.shape);t2=time.perf_counter();print(len(a),round((t1-t)*1000,2),round((t2-t1)*1000,2))
