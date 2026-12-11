import numpy as np,pandas as pd,sys
from analyze32 import difference
x=pd.read_csv(sys.argv[1]); rows=[]
for k in x.variant.unique():
 for im,v in x[x.variant==k].groupby('image'):
    def curve(d):
        d=d.sort_values(['bpp','psnr'],ascending=[True,False]); r=[]
        for a in d.itertuples():
            if not r or a.psnr>r[-1].psnr and a.bpp>r[-1].bpp:r.append(a)
        return [np.array([getattr(a,m) for a in r]) for m in ['psnr','bpp','encode_ms','decode_ms']]
    a=curve(x[(x.variant=='base')&(x.image==im)]);b=curve(v)
    if len(a[0])<2 or len(b[0])<2:continue
    lo=max(a[0][0],b[0][0]);hi=min(a[0][-1],b[0][-1]);overlap=max(0,hi-lo)/(a[0][-1]-a[0][0]);
    if overlap<=0:continue
    row={'variant':k,'image':im,'coverage':overlap,'lo_psnr':lo,'hi_psnr':hi}
    for i,m in enumerate(['rate','encode','decode'],1):row[m+'_log']=difference(a[0],np.log(a[i]),b[0],np.log(b[i]))
    rows.append(row)
y=pd.DataFrame(rows);y.to_csv(sys.argv[1].replace('.csv','_matched_time.csv'),index=False)
for k,g in y.groupby('variant'):
 print(k,len(g),round(g.coverage.mean(),3),*[round(np.expm1(g[m+'_log'].mean())*100,2) for m in ['rate','encode','decode']])
