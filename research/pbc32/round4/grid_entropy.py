import numpy as np
from numba import njit
import experiments as exp
import pbc3_ops as ops
from fast_features import Fused
from variants import VectorPBC3

@njit(cache=True)
def _context(l,u,ul,k):
    p=min(l,u) if ul>=max(l,u) else max(l,u) if ul<=min(l,u) else l+u-ul
    g=abs(l-u)+abs(l-ul)+abs(u-ul)
    grad=0 if g==0 else 1 if g<=2 else 2 if g<=6 else 3 if g<=14 else 4
    return p,grad*4+min(3,p*4//k)

@njit(cache=True)
def _prob(g0,gn,c0,cn,prefix,ctx):
    prior=(g0[prefix]+1)*4096//(gn[prefix]+2)
    return min(4095,max(1,(c0[ctx,prefix]*4096+8*prior)//(cn[ctx,prefix]+8)))

@njit(cache=True)
def _adapt(g0,gn,c0,cn,prefix,ctx,bit):
    g0[prefix]+=1-bit;gn[prefix]+=1;c0[ctx,prefix]+=1-bit;cn[ctx,prefix]+=1
    if gn[prefix]>=512:g0[prefix]=(g0[prefix]+1)//2;gn[prefix]=256
    if cn[ctx,prefix]>=512:c0[ctx,prefix]=(c0[ctx,prefix]+1)//2;cn[ctx,prefix]=256

@njit(cache=True)
def _emit(out,at,bit,pending):
    out[at>>3]|=np.uint8(bit<<(7-(at&7)));at+=1
    for _ in range(pending):
        out[at>>3]|=np.uint8((1-bit)<<(7-(at&7)));at+=1
    return at

@njit(cache=True)
def encode_grid(a,b):
    h,w=a.shape;k=1<<b;out=np.zeros(h*w*b*12//8+1024,np.uint8);at=0;pending=0
    low=np.int64(0);high=np.int64(0xffffffff);half=0x80000000;q=0x40000000;three=0xc0000000
    g0=np.zeros(k,np.int32);gn=np.zeros(k,np.int32);c0=np.zeros((20,k),np.int32);cn=np.zeros((20,k),np.int32)
    for y in range(h):
        for x in range(w):
            l=int(a[y,x-1]) if x else 0;u=int(a[y-1,x]) if y else 0;ul=int(a[y-1,x-1]) if y and x else 0
            p,ctx=_context(l,u,ul,k);d=(int(a[y,x])-p)&(k-1);symbol=2*d if d<k//2 else 2*(k-d)-1;prefix=1
            for j in range(b-1,-1,-1):
                bit=(symbol>>j)&1;prob=_prob(g0,gn,c0,cn,prefix,ctx);split=low+((high-low+1)*prob//4096)-1
                if bit:low=split+1
                else:high=split
                while True:
                    if high<half:at=_emit(out,at,0,pending);pending=0
                    elif low>=half:at=_emit(out,at,1,pending);pending=0;low-=half;high-=half
                    elif low>=q and high<three:pending+=1;low-=q;high-=q
                    else:break
                    low*=2;high=high*2+1
                _adapt(g0,gn,c0,cn,prefix,ctx,bit);prefix=2*prefix+bit
    pending+=1;at=_emit(out,at,0 if low<q else 1,pending)
    return out[:(at+7)//8].copy()

@njit(cache=True)
def _next(a,at):
    return (int(a[at>>3])>>(7-(at&7)))&1 if at<len(a)*8 else 0

@njit(cache=True)
def decode_grid(a,b,h,w):
    k=1<<b;out=np.empty((h,w),np.uint16);low=np.int64(0);high=np.int64(0xffffffff);value=np.int64(0);at=0
    half=0x80000000;q=0x40000000;three=0xc0000000
    for _ in range(32):value=value*2+_next(a,at);at+=1
    g0=np.zeros(k,np.int32);gn=np.zeros(k,np.int32);c0=np.zeros((20,k),np.int32);cn=np.zeros((20,k),np.int32)
    for y in range(h):
        for x in range(w):
            l=int(out[y,x-1]) if x else 0;u=int(out[y-1,x]) if y else 0;ul=int(out[y-1,x-1]) if y and x else 0
            p,ctx=_context(l,u,ul,k);prefix=1;symbol=0
            for j in range(b):
                prob=_prob(g0,gn,c0,cn,prefix,ctx);split=low+((high-low+1)*prob//4096)-1
                bit=int(value>split)
                if bit:low=split+1
                else:high=split
                while True:
                    if high<half:pass
                    elif low>=half:low-=half;high-=half;value-=half
                    elif low>=q and high<three:low-=q;high-=q;value-=q
                    else:break
                    low*=2;high=high*2+1;value=value*2+_next(a,at);at+=1
                _adapt(g0,gn,c0,cn,prefix,ctx,bit);prefix=2*prefix+bit;symbol=2*symbol+bit
            d=symbol//2 if symbol%2==0 else -(symbol+1)//2
            out[y,x]=(p+d)&(k-1)
    return out

def rank_order(pal):
    order=np.argsort(pal,kind='stable');inv=np.empty(len(order),np.uint16);inv[order]=np.arange(len(order),dtype=np.uint16);return order,inv

class Entropy(Fused):
    VERSION=6;CAP=250000;DEPTH=200;FRACTION=1.;QSHIFT=0.
    @classmethod
    def _write_patch(cls,bw,p,cb):
        bw.write(p['channel'],cb)
        for k in ('x','y','w','h'):bw.write(p[k],16)
        bw.write(0,1);bw.write(len(p['mask']),10)
        for v in p['mask']:bw.write(v,1)
        bw.write(p['neg'],8);bw.write(p['pos'],8);bw.write(p['max_bitcount'],4);bw.write(p['cell_size'],16)
        idx=p['indices'];b=p['bitcount'];coded=None
        if idx.size>=256 and b<=6:
            pal=ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],True);_,inv=rank_order(pal)
            coded=encode_grid(np.ascontiguousarray(inv[idx]),b)
        use=coded is not None and len(coded)*8+24<idx.size*b
        bw.write(int(use),1)
        if use:bw.write(len(coded),24);cls._write_grid(bw,coded,8)
        else:cls._write_grid(bw,idx.ravel(),b)
    @classmethod
    def _read_patch(cls,br,cb,positive_bias=True):
        c=br.read(cb);x,y,w,h=[br.read(16) for _ in range(4)];br.read(1);mask=[br.read(1) for _ in range(br.read(10))];neg,pos,mb,cs=br.read(8),br.read(8),br.read(4),br.read(16)
        b=ops.resolve_palette_bitcount(mask,mb,neg,pos,positive_bias);pal=ops.palette_generator(mask,mb,neg,pos,positive_bias);gh,gw=ops.ceil_div(h,cs),ops.ceil_div(w,cs)
        if br.read(1):
            size=br.read(24);a=cls._read_grid(br,size,8).astype(np.uint8);idx=decode_grid(a,b,gh,gw);order,_=rank_order(ops.palette_generator(mask,mb,neg,pos,True));idx=order[idx]
        else:idx=cls._read_grid(br,gh*gw,b).reshape(gh,gw)
        return c,x,y,w,h,cs,pal[idx],b
    @classmethod
    def _decode_to_canvas(cls,data,max_patches=None):
        return VectorPBC3._decode_to_canvas.__func__(cls,data,max_patches)
    @classmethod
    def pack(cls,bw,patches,cb,use_lzma,channels,warmup_split,stages):
        return super().pack(bw,patches,cb,use_lzma,channels,warmup_split,stages)

exp.CLASSES['ent250']=Entropy
exp.CLASSES['ent500']=type('Ent500',(Entropy,),dict(CAP=500000))

if __name__=='__main__':
    rng=np.random.default_rng(42)
    for b in range(1,7):
        for h,w in [(1,1),(3,7),(100,100),(128,512)]:
            x=rng.integers(0,1<<b,(h,w),dtype=np.uint16);a=encode_grid(x,b);assert np.array_equal(x,decode_grid(a,b,h,w))
            x=np.zeros((h,w),np.uint16);a=encode_grid(x,b);assert np.array_equal(x,decode_grid(a,b,h,w))
    print('48 range coder tests passed')

# Preserve the existing format while avoiding expanded bit arrays for byte payloads.
class EntropyFast(Entropy):
    @classmethod
    def _write_grid(cls,bw,flat,bitcount):
        if bitcount!=8:return super()._write_grid(bw,flat,bitcount)
        a=np.asarray(flat,dtype=np.uint8).ravel();n=bw.nbits
        if not a.size:return
        if not n:bw.data.extend(a.tobytes());return
        out=np.empty_like(a);out[0]=(bw.acc<<(8-n))|(int(a[0])>>n)
        out[1:]=(a[:-1]<<(8-n))|(a[1:]>>n)
        bw.data.extend(out.tobytes());bw.acc=int(a[-1])&((1<<n)-1)
    @classmethod
    def _read_grid(cls,br,n,bitcount):
        if bitcount!=8:return super()._read_grid(br,n,bitcount)
        a=np.frombuffer(br.data[br.i:br.i+n],dtype=np.uint8)
        if a.size!=n:raise EOFError('bitstream ended early')
        br.i+=n;k=br.nbits
        if not k or not n:return a.astype(np.uint16)
        out=np.empty(n,np.uint16);out[0]=(br.acc<<(8-k))|(int(a[0])>>k)
        out[1:]=(a[:-1]<<(8-k))|(a[1:]>>k)
        br.acc=int(a[-1])&((1<<k)-1);return out

for name,cap,depth,fraction,shift,kind in [
 ('ent250',250000,200,1.,0.,'C'),('ent500',500000,200,1.,0.,'C'),('ent650fit',650000,200,.8,-.05,'CB'),('ent500fit',500000,128,.65,-.05,'CB')]:
    exp.CLASSES[name]=type(name,(EntropyFast,),dict(CAP=cap,DEPTH=depth,FRACTION=fraction,QSHIFT=shift,KIND=kind))
