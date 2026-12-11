import numpy as np
from PIL import Image
from pbc3_types import BitWriter,BitReader,PBC3Config
from experiments import CLASSES,predict_grid,ErrorCache
from extras import HierarchyCache,tree_sum
import pbc3_ops as ops
import learned_filler as lf
from variants import VectorPBC3

rng=np.random.default_rng(42)
# Predictive transform and bitplane framing.
checks=0
for b in range(1,10):
    for h,w in ((1,1),(1,19),(11,1),(7,13),(32,64)):
        a=rng.integers(0,1<<b,(h,w),dtype=np.uint16)
        assert np.array_equal(a,predict_grid(predict_grid(a,b),b,True));checks+=1
        for off in range(8):
            bw=BitWriter();bw.write((1<<off)-1,off);CLASSES['E2']._write_grid(bw,a.ravel(),b);bw.write(21,5)
            br=BitReader(bw.finish());assert br.read(off)==(1<<off)-1
            assert np.array_equal(CLASSES['E2']._read_grid(br,h*w,b).reshape(h,w),a);assert br.read(5)==21;checks+=1
print('predictor and bitplane tests:',checks)
# Exact cache comparisons after local overlapping corrections, including partial edge blocks.
checks=0
for h,w,bs in ((51,39,8),(33,49,4),(64,64,1),(20,19,16)):
    t=rng.integers(0,256,(h,w,3),dtype=np.int32);cv=rng.integers(0,256,(h,w,3),dtype=np.int32)
    ca=ErrorCache(t,cv,bs);cb=HierarchyCache(t,cv,bs);cfg=PBC3Config(anchor_block_size=bs)
    for step in range(1,11):
        c=int(rng.integers(0,3));x,y=int(rng.integers(w)),int(rng.integers(h));pw,ph=int(rng.integers(1,w-x+1)),int(rng.integers(1,h-y+1));cv[y:y+ph,x:x+pw,c]+=rng.integers(-100,101,(ph,pw),dtype=np.int32)
        p=dict(channel=c,x=x,y=y,w=pw,h=ph);ca.update(p);cb.update(p)
        for k in range(3):
            e=np.abs(t[:,:,k]-np.clip(cv[:,:,k],0,255));assert np.array_equal(e,ca.err[k]);assert ca.sums[k]==e.sum();assert ca.sums[k]==cb.sums[k]
            for _ in range(5):
                x0,y0=int(rng.integers(w)),int(rng.integers(h));x1,y1=int(rng.integers(x0+1,w+1)),int(rng.integers(y0+1,h+1))
                assert tree_sum(cb.trees[k],cb.offsets,cb.n,bs,cb.err[k],x0,y0,x1,y1)==e[y0:y1,x0:x1].sum();checks+=1
        expected=lf.propose_boxes(t,cv,cfg,np.random.default_rng(step),c,step)
        assert ca.propose(t,cv,cfg,np.random.default_rng(step),c,step)==expected
        assert cb.propose(t,cv,cfg,np.random.default_rng(step),c,step)==expected;checks+=2
print('cache exact rectangle/proposal tests:',checks)
# RGB/RGBA, actual codecs, and baseline compatibility for the lossless-stream variants.
checks=0
for channels in (3,4):
    img=Image.fromarray(rng.integers(0,256,(101,127,channels),dtype=np.uint8));cfg=PBC3Config.balanced(patch_count=5,compute_final_mse=False,auto_downsample_max_pixels=5000)
    base=VectorPBC3.compress(img,cfg)
    for k in ('A','B','B2','C','C2','D','D_raw','D2','E','E2','F','G','G_fixed'):
        cls=CLASSES[k];r=cls.compress(img,cfg);d=cls.decompress(r.data);assert np.array_equal(np.asarray(r.image),np.asarray(d.image)),k
        if k in ('A','C','C2','E','E2'):assert np.array_equal(np.asarray(r.image),np.asarray(base.image)),k
        if k in ('C','C2'):assert r.data==base.data
        if k in ('E','E2','F','G'):
            if k!='E2':assert np.array_equal(np.asarray(cls.decompress(base.data).image),np.asarray(base.image))
        checks+=1
print('RGB/RGBA codec tests:',checks)
