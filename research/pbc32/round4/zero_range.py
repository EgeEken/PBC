import numpy as np
from numba import njit
import grid_range as gr
import grid_entropy as ge
from fast_context import FastContext, ctx, prob, adapt

@njit(cache=True,inline='always')
def put(out,at,low,rng,cache,cache_size,v,bit):
 bound=(rng>>12)*v
 if bit:low+=bound;rng-=bound
 else:rng=bound
 while rng<0x1000000:
  rng<<=8;at,low,cache,cache_size=gr._shift(out,at,low,cache,cache_size)
 return at,low,rng,cache,cache_size

@njit(cache=True,inline='always')
def get(a,at,code,rng,v):
 bound=(rng>>12)*v;bit=int(code>=bound)
 if bit:code-=bound;rng-=bound
 else:rng=bound
 while rng<0x1000000:
  if at>=len(a):raise ValueError('truncated')
  code=((code<<8)|int(a[at]))&0xffffffff;at+=1;rng<<=8
 return at,code,rng,bit

@njit(cache=True)
def encode(a,b):
 h,w=a.shape;k=1<<b;out=np.empty(h*w*(b+1)*12//8+1024,np.uint8);at=0
 low=np.int64(0);rng=np.int64(0xffffffff);cache=np.int64(0);cache_size=1
 g=np.full((20,k+1),2048,np.int32);m=np.zeros((5*k,k+1),np.int32)
 for y in range(h):
  for x in range(w):
   l=int(a[y,x-1]) if x else 0;u=int(a[y-1,x]) if y else 0;ul=int(a[y-1,x-1]) if y and x else 0
   p,c,dc=ctx(l,u,ul,k);delta=(int(a[y,x])-p)&(k-1);s=2*delta if delta<k//2 else 2*(k-delta)-1
   nonzero=int(s!=0);v=prob(g,m,k,c,dc);at,low,rng,cache,cache_size=put(out,at,low,rng,cache,cache_size,v,nonzero);adapt(g,m,k,c,dc,nonzero)
   if nonzero and b>1:
    prefix=1;t=s-1
    for j in range(b-1,-1,-1):
     # Exclude unused all-ones symbol, making the final branch deterministic.
     if j==0 and prefix==k-1:break
     bit=(t>>j)&1;v=prob(g,m,prefix,c,dc);at,low,rng,cache,cache_size=put(out,at,low,rng,cache,cache_size,v,bit);adapt(g,m,prefix,c,dc,bit);prefix=2*prefix+bit
 for _ in range(5):at,low,cache,cache_size=gr._shift(out,at,low,cache,cache_size)
 return out[:at].copy()

@njit(cache=True)
def decode(a,b,h,w):
 k=1<<b;out=np.empty((h,w),np.uint16);rng=np.int64(0xffffffff);code=np.int64(0);at=0
 if len(a)<5:raise ValueError('truncated')
 for _ in range(5):code=((code<<8)|int(a[at]))&0xffffffff;at+=1
 g=np.full((20,k+1),2048,np.int32);m=np.zeros((5*k,k+1),np.int32)
 for y in range(h):
  for x in range(w):
   l=int(out[y,x-1]) if x else 0;u=int(out[y-1,x]) if y else 0;ul=int(out[y-1,x-1]) if y and x else 0
   p,c,dc=ctx(l,u,ul,k);v=prob(g,m,k,c,dc);at,code,rng,nonzero=get(a,at,code,rng,v);adapt(g,m,k,c,dc,nonzero)
   if not nonzero:out[y,x]=p;continue
   prefix=1;t=0
   if b>1:
    for j in range(b-1,-1,-1):
     if j==0 and prefix==k-1:t*=2;break
     v=prob(g,m,prefix,c,dc);at,code,rng,bit=get(a,at,code,rng,v);adapt(g,m,prefix,c,dc,bit);prefix=2*prefix+bit;t=2*t+bit
   s=t+1;delta=s//2 if s%2==0 else -(s+1)//2;out[y,x]=(p+delta)&(k-1)
 return out

class ZeroContext(FastContext):
 VERSION=16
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
 import pbc3_ops as ops,fast_context as fc
 rng=np.random.default_rng(42)
 for b in range(1,7):
  for a in [rng.integers(0,1<<b,(120,140),dtype=np.uint16),np.zeros((128,128),np.uint16),np.arange(1<<b,dtype=np.uint16).reshape(1,-1)]:
   z=encode(a,b);assert np.array_equal(a,decode(z,b,*a.shape))
 print('18 zero shortcut roundtrips passed',flush=True)
 with open('/tmp/round4/zero_screen.csv','w') as f:
  wr=csv.writer(f);wr.writerow(['name','mode','bytes','encode_ms','decode_ms'])
  for path in sorted(Path('capture').glob('*.pkl')):
   _,patches,_,_,_,_,_=pickle.load(open(path,'rb'))
   for mode,enc,dec in [('fc',fc.encode,fc.decode),('zero',encode,decode)]:
    size=et=dt=0
    for p in patches:
     idx=p['indices'];b=p['bitcount']
     if idx.size<256 or b>6:continue
     pal=ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],True);_,inv=ge.rank_order(pal);a=np.ascontiguousarray(inv[idx]);t=time.perf_counter();z=enc(a,b);t1=time.perf_counter();d=dec(z,b,*a.shape);t2=time.perf_counter();assert np.array_equal(a,d)
     size+=min(len(z),int(np.ceil(a.size*b/8)));et+=(t1-t)*1000;dt+=(t2-t1)*1000
    wr.writerow([path.stem,mode,size,et,dt]);f.flush()
