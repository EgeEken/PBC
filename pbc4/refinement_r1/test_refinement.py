import hashlib
import unittest
import numpy as np
from pbc4_experimental import refine, warped, registry

class RefinementTests(unittest.TestCase):
    def test_roundtrip_prefix_and_invalid(self):
        for h,w in ((49,75),(75,49),(97,128),(13,19),(1,32)):
            y,x=np.indices((h,w))
            rgb=np.stack([(x*5+y*3)%256,((x-y)**2)%256,((x+1)*(y+1))%256],-1).astype(np.uint8)
            for variant in ("project3","ink","warp_project3","layered35"):
                with self.subTest(shape=(h,w),variant=variant):
                    stats={}
                    b=refine.encode(rgb,2048,variant,.45,stats)
                    canvas=refine.decode(b,return_canvas=True)
                    self.assertEqual(hashlib.sha256(canvas.tobytes()).hexdigest(),stats["canvas_sha256"])
                    self.assertEqual(refine.decode(b).shape,rgb.shape)
                    self.assertLessEqual(len(b),2048)
                    cut=stats["base_bytes"]
                    self.assertEqual(refine.decode(b[:cut],prefix=True).shape,rgb.shape)
                    with self.assertRaises(ValueError):refine.decode(b"XXXX"+b[4:])
                    if len(b)>cut:
                        with self.assertRaises(ValueError):refine.decode(b[:-1])
                        self.assertEqual(refine.decode(b[:-1],prefix=True).shape,rgb.shape)
                    if b.startswith(refine.WARP_MAGIC):
                        bad=bytearray(b);bad[refine.HDR.size]=0
                        with self.assertRaises(ValueError):refine.decode(bytes(bad))

    def test_palette_roundtrip(self):
        rng=np.random.default_rng(42)
        for k in (1,2,3,4,7,8):
            pal=np.arange(k,dtype=np.int16)*13
            ranks=rng.integers(0,k,(37,49),dtype=np.uint8)
            p=refine.payload(pal,ranks)
            self.assertTrue(np.array_equal(refine.read_payload(p,49,37,1),pal[ranks]))
            with self.assertRaises(ValueError):refine.read_payload(b"\x00\x00\x00\x00",49,37,1)

if __name__=="__main__":unittest.main()
