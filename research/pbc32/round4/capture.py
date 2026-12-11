import sys,pickle,time
from pathlib import Path
from PIL import Image
from native_bits import NativeExact
from pbc3_types import PBC3Config
class Capture(NativeExact):
 @classmethod
 def pack(cls,bw,patches,cb,use_lzma,channels,warmup_split,stages):
  cls.saved=(bw.finish(),patches,cb,use_lzma,channels,warmup_split,stages)
  return b''
paths=sorted(Path('../pbc32_next/hpt_data').glob('*'))
for p in paths[int(sys.argv[1])::int(sys.argv[2])]:
 with Image.open(p) as im:
  im.load()
  for preset in ['compression','balanced','quality','high_quality']:
   t=time.perf_counter(); r=Capture.compress(im,getattr(PBC3Config,preset)(compute_final_mse=False));
   with open(f'capture/{p.stem}_{preset}.pkl','wb') as f:pickle.dump(Capture.saved,f)
   print(p.name,preset,round((time.perf_counter()-t)*1000),flush=True)
