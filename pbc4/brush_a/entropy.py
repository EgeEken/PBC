import numpy as np
from numba import njit

@njit(cache=True,inline='always')
def _shift(out,at,low,cache,cache_size):
    low32=low&0xffffffff;carry=low>>32
    if low32<0xff000000 or carry!=0:
        out[at]=np.uint8((cache+carry)&255);at+=1
        for _ in range(cache_size-1):out[at]=np.uint8((255+carry)&255);at+=1
        cache=low32>>24;cache_size=0
    return at,(low32&0xffffff)<<8,cache,cache_size+1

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

@njit(cache=True,inline='always')
def put(out,at,low,rng,cache,cache_size,v,bit):
 bound=(rng>>12)*v
 if bit:low+=bound;rng-=bound
 else:rng=bound
 while rng<0x1000000:
  rng<<=8;at,low,cache,cache_size=_shift(out,at,low,cache,cache_size)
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
 for _ in range(5):at,low,cache,cache_size=_shift(out,at,low,cache,cache_size)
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

@njit(cache=True)
def pack(a,b,acc,nbits):
    out=np.empty((nbits+a.size*b)//8,np.uint8);at=0
    for v in a:
        acc=(acc<<b)|int(v);nbits+=b
        while nbits>=8:
            shift=nbits-8;out[at]=(acc>>shift)&255;at+=1;acc&=(1<<shift)-1;nbits-=8
    return out,acc,nbits

@njit(cache=True)
def unpack(a,n,b,acc,nbits):
    out=np.empty(n,np.uint16);at=0
    for i in range(n):
        while nbits<b:
            acc=(acc<<8)|int(a[at]);at+=1;nbits+=8
        shift=nbits-b;out[i]=acc>>shift;acc&=(1<<shift)-1;nbits-=b
    return out,acc,nbits

def rank_order(pal):
    order=np.argsort(pal,kind='stable');inv=np.empty(len(order),np.uint16);inv[order]=np.arange(len(order),dtype=np.uint16);return order,inv

