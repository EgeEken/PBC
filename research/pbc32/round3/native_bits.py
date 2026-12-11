import numpy as np
from numba import njit
import experiments as exp
from exact_search import Exact,RangeExact,RansExact
from grid_hybrid import HybridExact,Hybrid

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

class NativeBits:
    @classmethod
    def _write_grid(cls,bw,flat,bitcount):
        if bitcount==8:return super()._write_grid(bw,flat,bitcount)
        a=np.ascontiguousarray(flat,dtype=np.uint16).ravel();out,bw.acc,bw.nbits=pack(a,bitcount,bw.acc,bw.nbits);bw.data.extend(out.tobytes())
    @classmethod
    def _read_grid(cls,br,n,bitcount):
        if bitcount==8:return super()._read_grid(br,n,bitcount)
        count=max(0,(n*bitcount-br.nbits+7)//8);raw=br.data[br.i:br.i+count]
        if len(raw)!=count:raise EOFError('bitstream ended early')
        a,br.acc,br.nbits=unpack(np.frombuffer(raw,np.uint8),n,bitcount,br.acc,br.nbits);br.i+=count;return a

class NativeExact(NativeBits,Exact):pass
class NativeRange(NativeBits,RangeExact):pass
class NativeRans(NativeBits,RansExact):pass
class NativeHybrid(NativeBits,HybridExact):pass
exp.CLASSES.update(nativeexact=NativeExact,nativerange=NativeRange,nativerans=NativeRans,nativehybrid=NativeHybrid)
exp.CLASSES['nativehybrid500fit']=type('NativeHybrid500fit',(NativeBits,Hybrid),dict(CAP=500000,DEPTH=128,FRACTION=.65,QSHIFT=-.05,KIND='CB'))

if __name__=='__main__':
    from pbc3_types import BitReader,BitWriter
    from variants import VectorPBC3
    import time
    rng=np.random.default_rng(42)
    for b in range(1,10):
        for offset in range(8):
            for n in (0,1,2,7,9,65,123,10000):
                x=rng.integers(0,1<<b,n,dtype=np.uint16);v=int(rng.integers(0,1<<offset));a=BitWriter();c=BitWriter();a.write(v,offset);c.write(v,offset);VectorPBC3._write_grid(a,x,b);NativeHybrid._write_grid(c,x,b);assert (a.data,a.acc,a.nbits)==(c.data,c.acc,c.nbits)
                a.write(33,6);c.write(33,6);assert a.finish()==c.finish();r=BitReader(a.finish());s=BitReader(c.finish());assert r.read(offset)==s.read(offset);np.testing.assert_array_equal(VectorPBC3._read_grid(r,n,b),NativeHybrid._read_grid(s,n,b));assert (r.i,r.acc,r.nbits)==(s.i,s.acc,s.nbits);assert r.read(6)==s.read(6)==33
    print('576 native/byte packing tests passed')
    x=rng.integers(0,32,500000,dtype=np.uint16)
    for cl in (VectorPBC3,NativeHybrid):
        a=BitWriter();t=time.perf_counter();cl._write_grid(a,x,5);raw=a.finish();t1=time.perf_counter();cl._read_grid(BitReader(raw),len(x),5);t2=time.perf_counter();print(cl.__name__,(t1-t)*1000,(t2-t1)*1000)
