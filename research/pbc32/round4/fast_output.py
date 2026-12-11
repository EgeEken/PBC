import cv2
import numpy as np
from PIL import Image
from pbc3_types import PBC3Config,PBC3Result
from native_bits import NativeRange,NativeHybrid,NativeBits
from rd_quant import ExactQuant,FastQuant
from grid_hybrid import Hybrid
from grid_range import Range
import experiments as exp
import time
cv2.setNumThreads(1)

class FastOutput:
 @classmethod
 def _output_resize(cls,image,size):
  if image.size==size:return image
  return Image.fromarray(cv2.resize(np.asarray(image),size,interpolation=cv2.INTER_CUBIC))
 @classmethod
 def decompress(cls,data,max_patches=None):
  t=time.perf_counter()
  if isinstance(data,str):
   with open(data,'rb') as f:data=f.read()
  cv,color,ds,ow,oh,w,h,alpha,ch,n=cls._decode_to_canvas(data,max_patches=max_patches)
  img=cls._canvas_to_image(cv,color,alpha)
  if ds:img=cls._output_resize(img,(ow,oh))
  return PBC3Result(img,data,PBC3Config(color_space=color),None,time.perf_counter()-t,len(data)*8,ow or w,oh or h,w,h,channels=ch)

exp.CLASSES['cvrange']=type('CVRange',(FastOutput,NativeRange),dict(VERSION=9))
exp.CLASSES['cvhybrid']=type('CVHybrid',(FastOutput,NativeHybrid),dict(VERSION=10))
for lam in (24,64,160):
 exp.CLASSES[f'cvquant{lam}']=type(f'cvquant{lam}',(FastOutput,ExactQuant),dict(LAM=lam,VERSION=9))
for cap,fraction,shift in [(500000,.65,-.05),(750000,.5,-.05),(1000000,.4,-.05),(1000000,.3,-.12)]:
 for lam in (0,24,80):
  name=f'cvq{cap//1000}_{int(fraction*100)}_{int(-shift*100)}_{lam}'
  base=FastQuant if lam else type('PlainFast',(NativeBits,Hybrid),{})
  exp.CLASSES[name]=type(name,(FastOutput,base),dict(CAP=cap,FRACTION=fraction,QSHIFT=shift,LAM=lam,DEPTH=96,KIND='C',VERSION=10))
import exact_resize
class ExactOutput(FastOutput):
 @classmethod
 def _output_resize(cls,image,size):return exact_resize.resize(image,size)
exp.CLASSES['exrange']=type('EXRange',(ExactOutput,NativeRange),dict(VERSION=7))
exp.CLASSES['exhybrid']=type('EXHybrid',(ExactOutput,NativeHybrid),dict(VERSION=8))
for lam in (64,160):
 exp.CLASSES[f'exquant{lam}']=type(f'exquant{lam}',(ExactOutput,ExactQuant),dict(LAM=lam,VERSION=7))
