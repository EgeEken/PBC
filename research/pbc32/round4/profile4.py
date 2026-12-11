import dataclasses, numpy as np
import experiments as exp
from fast_output import FastOutput,ExactOutput
from rd_quant import FastQuant,ExactQuant
from native_bits import NativeBits
from grid_hybrid import Hybrid
from grid_range import Range
from fast_search import FastCache

class InitScaled(exp.DownsampleInitHead):
 FACTORS=(1.6,1.3,1.,1.)
 def candidates(self,residual,w,h,config):
  pairs=super().candidates(residual,w,h,config)
  q=config.learned_filler_q
  f=self.FACTORS[0 if q<.48 else 1 if q<.68 else 2 if q<.88 else 3]
  return list(dict.fromkeys((max(1,min(config.max_cell_size,round(c*f))),b) for c,b in pairs))

class Profile(FastOutput,FastQuant):
 VERSION=10;FACTORS=(1.6,1.3,1.,1.);LAM=64.;CAP=500000;FRACTION=.65;DEPTH=96;QSHIFT=-.05;KIND='C'
 @classmethod
 def compress_stream(cls,image,config=None,**kwargs):
  old=exp.DownsampleInitHead;exp.DownsampleInitHead=type('Scaled',(InitScaled,),dict(FACTORS=cls.FACTORS))
  try:yield from super().compress_stream(image,config,**kwargs)
  finally:exp.DownsampleInitHead=old

for cap,lam,fraction,shift in [(500000,64,.65,-.05),(500000,160,.8,-.02),(750000,64,.5,-.05),(750000,160,.65,-.02),(1000000,64,.45,-.08),(1000000,160,.6,-.05)]:
 name=f'prof{cap//1000}_{lam}'
 exp.CLASSES[name]=type(name,(Profile,),dict(CAP=cap,LAM=lam,FRACTION=fraction,QSHIFT=shift))
