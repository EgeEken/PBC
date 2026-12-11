import numpy as np
from PIL import Image
from pbc3_types import PBC3Config,BitReader,BitWriter
from variants import VectorPBC3
from native_bits import NativeExact,NativeRange,NativeHybrid
from fast_features import features
import pbc3_features as pf
import grid_entropy as ge
import grid_range as gr
import grid_rans as gs
import grid_hybrid as gh

rng=np.random.default_rng(42)
for i in range(100):
    h,w=rng.integers(1,160,2);t=rng.integers(0,256,(h,w,3),dtype=np.int32);cv=rng.integers(-100,400,(h,w,3),dtype=np.int32);args=(t,cv,(0,0,0,w,h),3,.6,w,h,50,3)
    np.testing.assert_array_equal(pf.extract_features(*args),features(*args))
print('100 exact feature-vector checks passed')
for enc,dec in [(ge.encode_grid,ge.decode_grid),(gr.encode_grid,gr.decode_grid),(gs.encode_grid,gs.decode_grid),(gh.encode_grid,gs.decode_grid)]:
    for b in range(1,7):
        for h,w in [(1,1),(3,7),(100,100),(128,512)]:
            for x in [rng.integers(0,1<<b,(h,w),dtype=np.uint16),np.zeros((h,w),np.uint16)]:
                np.testing.assert_array_equal(x,dec(enc(x,b),b,h,w))
print('192 entropy coder round trips passed')
for b in range(1,10):
    for offset in range(8):
        for n in (0,1,2,7,9,65,123,10000):
            x=rng.integers(0,1<<b,n,dtype=np.uint16);v=int(rng.integers(0,1<<offset));a=BitWriter();c=BitWriter();a.write(v,offset);c.write(v,offset);VectorPBC3._write_grid(a,x,b);NativeHybrid._write_grid(c,x,b);assert (a.data,a.acc,a.nbits)==(c.data,c.acc,c.nbits)
            a.write(33,6);c.write(33,6);assert a.finish()==c.finish();r=BitReader(a.finish());s=BitReader(c.finish());assert r.read(offset)==s.read(offset);np.testing.assert_array_equal(VectorPBC3._read_grid(r,n,b),NativeHybrid._read_grid(s,n,b));assert (r.i,r.acc,r.nbits)==(s.i,s.acc,s.nbits);assert r.read(6)==s.read(6)==33
print('576 native/byte packing tests passed')
count=0
for channels in (3,4):
    im=Image.fromarray(rng.integers(0,256,(128,160,channels),dtype=np.uint8))
    for color in ('RGB','YCbCr'):
        for bias in (False,True):
            for lz in (False,True):
                for warm in (-1,.5):
                    cfg=PBC3Config.balanced(color_space=color,positive_bias=bias,use_lzma=lz,patch_count=10,auto_downsample_max_pixels=4096,warm_downsample_max_pixels=8192,warmup_ratio=warm,compute_final_mse=False)
                    base=VectorPBC3.compress(im,cfg);a=np.asarray(base.image)
                    for cls in (NativeExact,NativeRange,NativeHybrid):
                        r=cls.compress(im,cfg)
                        if cls is NativeExact:assert r.data==base.data
                        np.testing.assert_array_equal(a,np.asarray(r.image));np.testing.assert_array_equal(a,np.asarray(cls.decompress(r.data).image))
                        for n in (1,3,7):
                            np.testing.assert_array_equal(np.asarray(VectorPBC3.decompress(base.data,max_patches=n).image),np.asarray(cls.decompress(r.data,max_patches=n).image))
                        count+=1
print(count,'end-to-end RGB/RGBA, bias, LZMA, warmup and progressive comparisons passed')
