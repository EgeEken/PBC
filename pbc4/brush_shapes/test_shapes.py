import hashlib
import numpy as np
from PIL import Image
import codec_shapes as codec

def test():
    rng=np.random.default_rng(42)
    a=np.zeros((137,183,3),np.uint8)
    a[:]=[35,80,120]
    for y in range(len(a)):
        x=round(80+30*np.sin(y/30))
        a[y,max(0,x-9):min(a.shape[1],x+15)]=[200,140,45]
    a=np.clip(a.astype(np.int16)+rng.integers(-12,13,a.shape),0,255).astype(np.uint8)
    for rgb in (a,a.transpose(1,0,2).copy(),np.array(Image.fromarray(a).resize((41,29)))):
        for v in codec.VARIANTS:
            for n in (500,1800):
                stats={};b=codec.encode(rgb,n,v,.45,stats)
                assert len(b)<=n and codec.decode(b).shape==rgb.shape
                assert hashlib.sha256(codec.decode(b,return_canvas=True).tobytes()).hexdigest()==stats["canvas_sha256"]
                for broken in (b[:5],b[:-1],b"BAD!"+b[4:]):
                    try:codec.decode(broken)
                    except (ValueError,RuntimeError,IndexError):pass
                    else:raise AssertionError("invalid stream accepted")
    print("24 round trips: encoder and decoder canvases identical; limits and truncation checks passed")
if __name__=="__main__":test()
