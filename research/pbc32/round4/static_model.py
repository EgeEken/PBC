import numpy as np
from numba import njit
import grid_entropy as ge
import grid_range as gr
from functools import lru_cache

S=8; TOT=1<<S; LOW=1<<23
@njit(cache=True)
def context(l,u,ul,k,mode):
 p=min(l,u) if ul>=max(l,u) else max(l,u) if ul<=min(l,u) else l+u-ul
 g=abs(l-u)+abs(l-ul)+abs(u-ul)
 gb=0 if g==0 else 1 if g<=2 else 2 if g<=6 else 3 if g<=14 else 4
 if mode==0:c=gb*4+min(3,p*4//k)
 elif mode==1:c=gb
 elif mode==2:c=gb*k+p
 elif mode==3:c=(gb*4+min(3,p*4//k))*3+(0 if l==u else 1 if l<u else 2)
 elif mode==4:c=(min(3,l*4//k)*4+min(3,u*4//k))*5+gb
 elif mode==5:c=(min(3,p*4//k)*5+gb)*3+(0 if ul<=min(l,u) else 1 if ul>=max(l,u) else 2)
 elif mode==6:c=l*k+u
 else:c=0
 return p,c
@njit(cache=True)
def symbols(a,k,mode,nctx):
 h,w=a.shape;hist=np.zeros((nctx,k),np.int64);sym=np.empty(h*w,np.uint16);ctxs=np.empty(h*w,np.uint16);i=0
 for y in range(h):
  for x in range(w):
   l=int(a[y,x-1]) if x else 0;u=int(a[y-1,x]) if y else 0;ul=int(a[y-1,x-1]) if y and x else 0
   p,c=context(l,u,ul,k,mode);d=(int(a[y,x])-p)%k;s=2*d if d<(k+1)//2 else 2*(k-d)-1
   sym[i]=s;ctxs[i]=c;hist[c,s]+=1;i+=1
 return sym,ctxs,hist
@njit(cache=True)
def norm(hist):
 f=np.zeros(hist.shape,np.int64);nctx,k=hist.shape
 for c in range(nctx):
  n=hist[c].sum()
  if n==0:f[c,0]=TOT-1;f[c,1]=1;continue
  for s in range(k):
   if hist[c,s]:f[c,s]=max(1,hist[c,s]*TOT//n)
  delta=TOT-f[c].sum();s=np.argmax(f[c]);f[c,s]+=delta
  if f[c,s]==TOT:f[c,s]=TOT-1;f[c,(s+1)%k]=1
  if f[c,s]<1:raise ValueError('bad normalization')
 return f
@njit(cache=True)
def cum(f):
 a=np.empty_like(f)
 for i in range(f.shape[0]):
  t=0
  for j in range(f.shape[1]):a[i,j]=t;t+=f[i,j]
 return a
@njit(cache=True)
def encode(sym,ctx,f,cu):
 out=np.empty(len(sym)*2+32,np.uint8);at=0;state=np.int64(LOW)
 for i in range(len(sym)-1,-1,-1):
  s=int(sym[i]);c=int(ctx[i]);freq=f[c,s];start=cu[c,s];limit=((LOW>>S)<<8)*freq
  while state>=limit:out[at]=state&255;at+=1;state>>=8
  state=((state//freq)<<S)+(state%freq)+start
 for i in range(4):out[at]=(state>>(8*i))&255;at+=1
 return out[:at][::-1].copy()
@njit(cache=True)
def decode(a,k,h,w,f,cu,mode):
 nctx=f.shape[0];lut=np.empty((nctx,TOT),np.uint32)
 for c in range(nctx):
  for s in range(k):
   for i in range(cu[c,s],cu[c,s]+f[c,s]):lut[c,i]=s|(f[c,s]<<8)|(cu[c,s]<<17)
 if len(a)<4:raise ValueError('truncated')
 state=np.int64(0);at=4
 for i in range(4):state=(state<<8)|int(a[i])
 out=np.empty((h,w),np.uint16)
 for y in range(h):
  for x in range(w):
   l=int(out[y,x-1]) if x else 0;u=int(out[y-1,x]) if y else 0;ul=int(out[y-1,x-1]) if y and x else 0
   p,c=context(l,u,ul,k,mode);slot=state&(TOT-1);v=lut[c,slot];s=v&255;state=((v>>8)&511)*(state>>S)+slot-(v>>17)
   while state<LOW:
    if at>=len(a):raise ValueError('truncated')
    state=(state<<8)|int(a[at]);at+=1
   d=s//2 if s%2==0 else -(s+1)//2;out[y,x]=(p+d)%k
 if at!=len(a) or state!=LOW:raise ValueError('invalid termination')
 return out

def ncontexts(k,mode):return [20,5,5*k,60,80,60,k*k,1][mode]
def encode_mode(a,k,mode):
 sym,ctx,hist=symbols(a,k,mode,ncontexts(k,mode));f=norm(hist);cu=cum(f);coded=encode(sym,ctx,f,cu)
 return bytes([mode])+f[:,:-1].astype(np.uint8).tobytes()+coded.tobytes(),hist

def decode_mode(a,k,h,w):
 mode=a[0];nc=ncontexts(k,mode);n=nc*(k-1);f=np.empty((nc,k),np.int64);f[:,:-1]=np.frombuffer(a[1:n+1],np.uint8).reshape(nc,k-1);f[:,-1]=TOT-f[:,:-1].sum(axis=1)
 if np.any(f<0):raise ValueError('bad frequencies')
 return decode(np.frombuffer(a[n+1:],np.uint8),k,h,w,f,cum(f),mode)

def unique_ranks(pal,idx):
 vals,inv=np.unique(pal,return_inverse=True);return vals,np.ascontiguousarray(inv[idx],dtype=np.uint16)
