import dataclasses, numpy as np
import cv2
from PIL import Image
from fast_context import FastContext
from fast_output import FastOutput,ExactOutput
from rd_quant import QuantMixin
import experiments as exp

class FastContextExact(ExactOutput,FastContext):VERSION=14
class FastContextCV(FastOutput,FastContext):VERSION=15
class FastQuantCV(QuantMixin,FastContextCV):
 SHIFT=0.;SHARP=0.;DOWNSAMPLE='pil';BUDGET=1.
 @classmethod
 def compress_stream(cls,image,config=None,**kwargs):
  cfg=dataclasses.replace(config,learned_filler_q=float(np.clip(config.learned_filler_q+cls.SHIFT,0.,1.)),patch_count=max(1,round(config.patch_count*cls.BUDGET)))
  yield from super().compress_stream(image,cfg,**kwargs)
 @classmethod
 def _downsample_image(cls,img,rate):
  a=super()._downsample_image(img,rate)
  if a.size==img.size or not cls.SHARP and cls.DOWNSAMPLE=='pil':return a
  if cls.DOWNSAMPLE=='area':x=cv2.resize(np.asarray(img),a.size,interpolation=cv2.INTER_AREA).astype(np.float32)
  else:x=np.asarray(a,dtype=np.float32)
  if cls.SHARP:
   x=x+cls.SHARP*(x-cv2.GaussianBlur(x,(3,3),0.))
  return Image.fromarray(np.rint(np.clip(x,0,255)).astype(np.uint8),mode=img.mode)

exp.CLASSES.update(fc_exact=FastContextExact,fc_cv=FastContextCV)
for name,lam,shift,sharp,ds,budget in [('fcq64',64,0,0,'pil',1),('fcq100',100,.03,0,'pil',1),('fcq160',160,.05,0,'pil',1),('fcq100s',100,.03,.35,'pil',1),('fcq160s',160,.05,.35,'pil',1),('fcq100a',100,.03,.25,'area',1),('fcq100short',100,.06,.25,'pil',.75)]:
 exp.CLASSES[name]=type(name,(FastQuantCV,),dict(LAM=lam,SHIFT=shift,SHARP=sharp,DOWNSAMPLE=ds,BUDGET=budget))
from zero_range import ZeroContext
class ZeroExact(ExactOutput,ZeroContext):VERSION=16
class ZeroCV(FastOutput,ZeroContext):VERSION=17
class ZeroQuantCV(FastQuantCV,ZeroContext):
 VERSION=17
 # Override the entropy functions, because FastQuantCV inherits FastContext before ZeroContext.
 _write_patch=classmethod(ZeroContext._write_patch.__func__)
 _read_patch=classmethod(ZeroContext._read_patch.__func__)
exp.CLASSES.update(zero_exact=ZeroExact,zero_cv=ZeroCV)
for name,lam,shift,sharp,ds,budget in [('zq64',64,0,0,'pil',1),('zq100s',100,.03,.35,'pil',1)]:
 exp.CLASSES[name]=type(name,(ZeroQuantCV,),dict(LAM=lam,SHIFT=shift,SHARP=sharp,DOWNSAMPLE=ds,BUDGET=budget))
