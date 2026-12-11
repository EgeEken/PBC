import numpy as np
from numba import njit
import grid_range as gr
import grid_entropy as ge
from native_bits import NativeRange
import experiments as exp

@njit(cache=True,inline='always')
def ctx(l,u,ul,k):
 p=min(l,u) if ul>=max(l,u) else max(l,u) if ul<=min(l,u) else l+u-ul
 g=abs(l-u)+abs(l-ul)+abs(u-ul)
 gb=0 if g==0 else 1 if g<=2 else 2 if g<=6 else 3 if g<=14 else 4
 return p,gb*4+min(3,p*4//k),gb*k+p

@njit(cache=True,inline='always')
def prob(g,m,p,c,d):
 q=int(m[d,p]);base=int(g[c,p]);return base if q==0 else (3*q+base)>>2

@njit(cache=True,inline='always')
def adapt(g,m,p,c,d,bit):
 # 12-bit probabilities; zero marks unused detailed context.
 target=4095 if bit==0 else 1
 q=int(g[c,p]);z=int(m[d,p]);z=q if z==0 else z
 g[c,p]=q+((target-q)>>5)
 m[d,p]=z+((target-z)>>4)

@njit(cache=True)
def encode(a,b):
 h,w=a.shape;k=1<<b;out=np.empty(h*w*b*12//8+1024,np.uint8);at=0
 low=np.int64(0);rng=np.int64(0xffffffff);cache=np.int64(0);cache_size=1
 g=np.full((20,k),2048,np.int32);m=np.zeros((5*k,k),np.int32)
 for y in range(h):
  for x in range(w):
   l=int(a[y,x-1]) if x else 0;u=int(a[y-1,x]) if y else 0;ul=int(a[y-1,x-1]) if y and x else 0
   p,c,dc=ctx(l,u,ul,k);delta=(int(a[y,x])-p)&(k-1);s=2*delta if delta<k//2 else 2*(k-delta)-1;prefix=1
   for j in range(b-1,-1,-1):
    bit=(s>>j)&1;v=prob(g,m,prefix,c,dc);bound=(rng>>12)*v
    if bit:low+=bound;rng-=bound
    else:rng=bound
    while rng<0x1000000:rng<<=8;at,low,cache,cache_size=gr._shift(out,at,low,cache,cache_size)
    adapt(g,m,prefix,c,dc,bit);prefix=2*prefix+bit
 for _ in range(5):at,low,cache,cache_size=gr._shift(out,at,low,cache,cache_size)
 return out[:at].copy()

@njit(cache=True)
def decode(a,b,h,w):
 k=1<<b;out=np.empty((h,w),np.uint16);rng=np.int64(0xffffffff);code=np.int64(0);at=0
 for _ in range(5):code=((code<<8)|int(a[at]))&0xffffffff;at+=1
 g=np.full((20,k),2048,np.int32);m=np.zeros((5*k,k),np.int32)
 for y in range(h):
  for x in range(w):
   l=int(out[y,x-1]) if x else 0;u=int(out[y-1,x]) if y else 0;ul=int(out[y-1,x-1]) if y and x else 0
   p,c,dc=ctx(l,u,ul,k);prefix=1;s=0
   for _ in range(b):
    v=prob(g,m,prefix,c,dc);bound=(rng>>12)*v;bit=int(code>=bound)
    if bit:code-=bound;rng-=bound
    else:rng=bound
    while rng<0x1000000:
     if at>=len(a):raise ValueError('truncated')
     code=((code<<8)|int(a[at]))&0xffffffff;at+=1;rng<<=8
    adapt(g,m,prefix,c,dc,bit);prefix=2*prefix+bit;s=2*s+bit
   delta=s//2 if s%2==0 else -(s+1)//2;out[y,x]=(p+delta)&(k-1)
 return out

class FastContext(NativeRange):
 VERSION=14
 @classmethod
 def _write_patch(cls,*args,**kwargs):
  old=ge.encode_grid;ge.encode_grid=encode
  try:return ge.EntropyFast._write_patch.__func__(cls,*args,**kwargs)
  finally:ge.encode_grid=old
 @classmethod
 def _read_patch(cls,*args,**kwargs):
  old=ge.decode_grid;ge.decode_grid=decode
  try:return ge.EntropyFast._read_patch.__func__(cls,*args,**kwargs)
  finally:ge.decode_grid=old

if __name__=='__main__':
 import time,pickle,csv
 from pathlib import Path
 import pbc3_ops as ops
 rng=np.random.default_rng(42)
 for b in range(1,7):
  for a in [rng.integers(0,1<<b,(120,140),dtype=np.uint16),np.zeros((128,128),np.uint16)]:
   z=encode(a,b);assert np.array_equal(a,decode(z,b,*a.shape))
 print('12 fast context roundtrips passed',flush=True)
 with open('/tmp/round4/fastcontext.csv','w') as f:
  wr=csv.writer(f);wr.writerow(['name','mode','bytes','encode_ms','decode_ms'])
  for path in sorted(Path('capture').glob('*.pkl')):
   _,patches,_,_,_,_,_=pickle.load(open(path,'rb'))
   for mode in (0,1):
    size=et=dt=0
    for p in patches:
     idx=p['indices'];b=p['bitcount']
     if idx.size<256 or b>6:continue
     pal=ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],True);_,inv=ge.rank_order(pal);a=np.ascontiguousarray(inv[idx]);t=time.perf_counter();z=gr.encode_grid(a,b) if mode==0 else encode(a,b);t1=time.perf_counter();d=gr.decode_grid(z,b,*a.shape) if mode==0 else decode(z,b,*a.shape);t2=time.perf_counter();assert np.array_equal(a,d)
     size+=min(len(z),int(np.ceil(a.size*b/8)));et+=(t1-t)*1000;dt+=(t2-t1)*1000
    wr.writerow([path.stem,mode,size,et,dt]);f.flush()
