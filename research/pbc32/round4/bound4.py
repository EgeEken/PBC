import glob,pickle,csv
import numpy as np
import pbc3_ops as ops
import static_model as sm
from pathlib import Path

def entropy(h):
 return float(np.sum(h*np.log2(np.maximum(1,h.sum(axis=1,keepdims=True))/np.maximum(1,h))))
with open('/tmp/round4/bound.csv','w') as f:
 w=csv.writer(f);w.writerow(['name','raw_bytes','symbols','duplicate_saving_bytes','entropy_0','entropy_1','entropy_2','entropy_3','entropy_4','entropy_5','entropy_6','entropy_7'])
 for path in sorted(Path('capture').glob('*.pkl')):
  hdr,patches,cb,use,ch,ws,st=pickle.load(open(path,'rb'));raw=n=dup=0;hs=np.zeros(8)
  for p in patches:
   idx=p['indices'];b=p['bitcount'];pal=ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],True);vals,a=sm.unique_ranks(pal,idx);k=len(vals);raw+=idx.size*b/8;n+=idx.size;dup+=idx.size*(b-np.log2(k))/8
   if k==1:continue
   for mode in range(8):
    if k>64 and mode==6:hs[mode]+=idx.size*b/8;continue
    _,_,h=sm.symbols(a,k,mode,sm.ncontexts(k,mode));hs[mode]+=entropy(h)/8
  w.writerow([path.stem,raw,n,dup,*hs]);f.flush()
