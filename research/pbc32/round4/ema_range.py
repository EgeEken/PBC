import numpy as np
from numba import njit
import grid_range as gr
import grid_entropy as ge
from native_bits import NativeRange
import experiments as exp

@njit(cache=True,inline='always')
def context(l,u,ul,k):
 p=min(l,u) if ul>=max(l,u) else max(l,u) if ul<=min(l,u) else l+u-ul
 g=abs(l-u)+abs(l-ul)+abs(u-ul)
 gb=0 if g==0 else 1 if g<=2 else 2 if g<=6 else 3 if g<=14 else 4
 c=gb*4+min(3,p*4//k)
 d=gb*k+p
 e=l*k+u
 return p,c,d,e

@njit(cache=True,inline='always')
def pred(g,m,d,e,gn,mn,dn,en,p,c,dc,ec,mode):
 gp=int(g[p]);mp=int(m[c,p]);dp=int(d[dc,p]);ep=int(e[ec,p])
 # Local probability backs off to the global predictor when rarely observed.
 a=min(16,int(mn[c,p]));b=min(16,int(dn[dc,p]));q=((16-a)*gp+a*mp)>>4
 if mode>=1:q=((24-b)*q+b*dp)//24
 if mode>=2:
  n=min(16,int(en[ec,p]));q=((32-n)*q+n*ep)>>5
 return max(1,min(4095,q))

@njit(cache=True,inline='always')
def update(g,m,d,e,gn,mn,dn,en,p,c,dc,ec,bit,mode):
 target=4095 if bit==0 else 1
 g[p]+=((target-int(g[p]))>>5)
 if mn[c,p]==0:m[c,p]=g[p]
 m[c,p]+=((target-int(m[c,p]))>>4);mn[c,p]=min(255,mn[c,p]+1)
 if mode>=1:
  if dn[dc,p]==0:d[dc,p]=m[c,p]
  d[dc,p]+=((target-int(d[dc,p]))>>4);dn[dc,p]=min(255,dn[dc,p]+1)
 if mode>=2:
  if en[ec,p]==0:e[ec,p]=d[dc,p]
  e[ec,p]+=((target-int(e[ec,p]))>>4);en[ec,p]=min(255,en[ec,p]+1)

@njit(cache=True)
def encode(a,b,mode):
 h,w=a.shape;k=1<<b;out=np.empty(h*w*b*12//8+1024,np.uint8);at=0
 low=np.int64(0);rng=np.int64(0xffffffff);cache=np.int64(0);cache_size=1
 g=np.full(k,2048,np.int32);m=np.full((20,k),2048,np.int32);d=np.full((5*k,k),2048,np.int32);e=np.full((k*k,k),2048,np.int32)
 gn=np.zeros(k,np.uint8);mn=np.zeros((20,k),np.uint8);dn=np.zeros((5*k,k),np.uint8);en=np.zeros((k*k,k),np.uint8)
 for y in range(h):
  for x in range(w):
   l=int(a[y,x-1]) if x else 0;u=int(a[y-1,x]) if y else 0;ul=int(a[y-1,x-1]) if y and x else 0
   p,c,dc,ec=context(l,u,ul,k);delta=(int(a[y,x])-p)&(k-1);s=2*delta if delta<k//2 else 2*(k-delta)-1;prefix=1
   for j in range(b-1,-1,-1):
    bit=(s>>j)&1;prob=pred(g,m,d,e,gn,mn,dn,en,prefix,c,dc,ec,mode);bound=(rng>>12)*prob
    if bit:low+=bound;rng-=bound
    else:rng=bound
    while rng<0x1000000:rng<<=8;at,low,cache,cache_size=gr._shift(out,at,low,cache,cache_size)
    update(g,m,d,e,gn,mn,dn,en,prefix,c,dc,ec,bit,mode);prefix=2*prefix+bit
 for _ in range(5):at,low,cache,cache_size=gr._shift(out,at,low,cache,cache_size)
 return out[:at].copy()

@njit(cache=True)
def decode(a,b,h,w,mode):
 k=1<<b;out=np.empty((h,w),np.uint16);rng=np.int64(0xffffffff);code=np.int64(0);at=0
 for _ in range(5):code=((code<<8)|int(a[at]))&0xffffffff;at+=1
 g=np.full(k,2048,np.int32);m=np.full((20,k),2048,np.int32);d=np.full((5*k,k),2048,np.int32);e=np.full((k*k,k),2048,np.int32)
 gn=np.zeros(k,np.uint8);mn=np.zeros((20,k),np.uint8);dn=np.zeros((5*k,k),np.uint8);en=np.zeros((k*k,k),np.uint8)
 for y in range(h):
  for x in range(w):
   l=int(out[y,x-1]) if x else 0;u=int(out[y-1,x]) if y else 0;ul=int(out[y-1,x-1]) if y and x else 0
   p,c,dc,ec=context(l,u,ul,k);prefix=1;s=0
   for _ in range(b):
    prob=pred(g,m,d,e,gn,mn,dn,en,prefix,c,dc,ec,mode);bound=(rng>>12)*prob;bit=int(code>=bound)
    if bit:code-=bound;rng-=bound
    else:rng=bound
    while rng<0x1000000:
     if at>=len(a):raise ValueError('truncated')
     code=((code<<8)|int(a[at]))&0xffffffff;at+=1;rng<<=8
    update(g,m,d,e,gn,mn,dn,en,prefix,c,dc,ec,bit,mode);prefix=2*prefix+bit;s=2*s+bit
   delta=s//2 if s%2==0 else -(s+1)//2;out[y,x]=(p+delta)&(k-1)
 return out

class EMARange(NativeRange):
 VERSION=13;MODE=0
 @classmethod
 def _write_patch(cls,*args,**kwargs):
  old=ge.encode_grid;ge.encode_grid=lambda a,b:encode(a,b,cls.MODE)
  try:return ge.EntropyFast._write_patch.__func__(cls,*args,**kwargs)
  finally:ge.encode_grid=old
 @classmethod
 def _read_patch(cls,*args,**kwargs):
  old=ge.decode_grid;ge.decode_grid=lambda a,b,h,w:decode(a,b,h,w,cls.MODE)
  try:return ge.EntropyFast._read_patch.__func__(cls,*args,**kwargs)
  finally:ge.decode_grid=old

if __name__=='__main__':
 import time,pickle,csv
 from pathlib import Path
 import pbc3_ops as ops
 rng=np.random.default_rng(42)
 for mode in range(3):
  for b in range(1,7):
   a=rng.integers(0,1<<b,(120,140),dtype=np.uint16);z=encode(a,b,mode);assert np.array_equal(a,decode(z,b,*a.shape,mode))
 print('18 EMA roundtrips passed',flush=True)
 with open('/tmp/round4/ema.csv','w') as f:
  wr=csv.writer(f);wr.writerow(['name','mode','bytes','encode_ms','decode_ms'])
  for path in sorted(Path('capture').glob('*.pkl')):
   if not any(path.stem.startswith(n+'_') for n in ('cat','coast','googlewiki','monkey','mario64','field')):continue
   _,patches,_,_,_,_,_=pickle.load(open(path,'rb'))
   for mode in (-1,0,1,2):
    size=et=dt=0
    for p in patches:
     idx=p['indices'];b=p['bitcount']
     if idx.size<256 or b>6:continue
     pal=ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],True);_,inv=ge.rank_order(pal);a=np.ascontiguousarray(inv[idx]);t=time.perf_counter();z=gr.encode_grid(a,b) if mode==-1 else encode(a,b,mode);t1=time.perf_counter();d=gr.decode_grid(z,b,*a.shape) if mode==-1 else decode(z,b,*a.shape,mode);t2=time.perf_counter();assert np.array_equal(a,d)
     size+=min(len(z),int(np.ceil(a.size*b/8)));et+=(t1-t)*1000;dt+=(t2-t1)*1000
    wr.writerow([path.stem,mode,size,et,dt]);f.flush()
