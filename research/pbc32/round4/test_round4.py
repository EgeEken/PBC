import numpy as np
from PIL import Image
from pbc3_types import PBC3Config
from variants import VectorPBC3
from final4 import FastContextExact,ZeroExact,ZeroCV
import fast_context,zero_range,exact_resize
rng=np.random.default_rng(42)
count=0
for mod in (fast_context,zero_range):
 for b in range(1,7):
  for h,w in ((1,1),(3,7),(100,100),(128,512)):
   for a in (rng.integers(0,1<<b,(h,w),dtype=np.uint16),np.zeros((h,w),np.uint16),np.full((h,w),(1<<b)-1,np.uint16)):
    np.testing.assert_array_equal(a,mod.decode(mod.encode(a,b),b,h,w));count+=1
print(count,'context entropy round trips passed',flush=True)
for i in range(100):
 w,h=rng.integers(1,100,2);m,n=w+int(rng.integers(0,200)),h+int(rng.integers(0,200));im=Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8))
 np.testing.assert_array_equal(np.asarray(im.resize((m,n),Image.Resampling.BICUBIC)),np.asarray(exact_resize.resize(im,(m,n))))
print('100 exact resize checks passed',flush=True)
count=0
for channels in (3,4):
 im=Image.fromarray(rng.integers(0,256,(128,160,channels),dtype=np.uint8))
 for color in ('RGB','YCbCr'):
  for bias in (False,True):
   for lzma in (False,True):
    for warm in (-1,.5):
     cfg=PBC3Config.balanced(color_space=color,positive_bias=bias,use_lzma=lzma,patch_count=10,auto_downsample_max_pixels=4096,warm_downsample_max_pixels=8192,warmup_ratio=warm,compute_final_mse=False)
     base=VectorPBC3.compress(im,cfg);a=np.asarray(base.image)
     for cls in (FastContextExact,ZeroExact,ZeroCV):
      r=cls.compress(im,cfg);d=cls.decompress(r.data);np.testing.assert_array_equal(np.asarray(r.image),np.asarray(d.image))
      if cls is not ZeroCV:
       np.testing.assert_array_equal(a,np.asarray(d.image))
       for n in (1,3,7):np.testing.assert_array_equal(np.asarray(VectorPBC3.decompress(base.data,max_patches=n).image),np.asarray(cls.decompress(r.data,max_patches=n).image))
      count+=1
print(count,'codec RGB/RGBA, bias, LZMA, warmup and progressive comparisons passed',flush=True)
