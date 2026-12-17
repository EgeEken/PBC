import struct
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import macro,codec,fast


class TestBrushes(unittest.TestCase):
    def test_exact_cubic_and_color(self):
        rng=np.random.default_rng(42)
        for _ in range(50):
            w,h=rng.integers(1,60,2);ow=w+rng.integers(0,200);oh=h+rng.integers(0,200)
            a=rng.integers(0,256,(h,w),dtype=np.uint8);o=np.empty((oh,ow),np.uint8)
            fast.resize_into(a,o)
            self.assertTrue(np.array_equal(o,np.array(Image.fromarray(a).resize((ow,oh),Image.Resampling.BICUBIC))))
        a=rng.integers(0,256,(3,750,1050),dtype=np.uint8)
        ref=np.array(Image.fromarray(a.transpose(1,2,0),mode="YCbCr").convert("RGB"))
        self.assertTrue(np.array_equal(ref,fast.rgb_out(a,*fast.color_tables())))

    def test_small_random_dimensions(self):
        rng=np.random.default_rng(19)
        for h,w in ((1,1),(3,7),(11,5),(21,19),(31,39)):
            a=rng.integers(0,256,(h,w,3),dtype=np.uint8)
            for variant in ("palette_full","fovea_full","guided"):
                b=macro.encode(a,700,variant)
                self.assertLessEqual(len(b),700)
                ref=macro.decode(b)
                self.assertEqual(ref.shape,a.shape)
                self.assertTrue(np.array_equal(ref,macro.decode(b,fast_path=True)))

    def test_stream_prefixes(self):
        p=Path("brush4/run/flower/compression-macro-fovea_full-0.45.bin")
        b=p.read_bytes()
        _,w,h=macro.HDR.unpack_from(b)
        _,i,_=macro._base_decode(b,w,h)
        base=macro.decode(b[:i],fast_path=True)
        self.assertTrue(np.array_equal(base,macro.decode(b[:i+1],prefix=True,fast_path=True)))
        with self.assertRaises(ValueError):macro.decode(b[:i+1],fast_path=True)
        with self.assertRaises(ValueError):macro.decode(b"bad")
        corrupted=bytearray(b);corrupted[0]=0
        with self.assertRaises(ValueError):macro.decode(corrupted)
        with self.assertRaises(ValueError):macro.decode(b[:-1],fast_path=True)

    def test_micro_prefix(self):
        b=Path("brush4/run/flower/compression-small-rect-0.45.bin").read_bytes()
        *_,n=codec.HDR.unpack_from(b)
        end=codec.HDR.size+n
        self.assertTrue(np.array_equal(codec.decode(b[:end]),codec.decode(b[:end+1],prefix=True)))
        with self.assertRaises(ValueError):codec.decode(b[:end+1])
        with self.assertRaises(ValueError):codec.decode(b"bad")


if __name__=="__main__":unittest.main()
