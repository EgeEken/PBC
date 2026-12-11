import argparse
from pathlib import Path
import numpy as np
import pandas as pd

METRICS=['bytes','bpp','mse','psnr','encode_ms','decode_ms']

def frontier(df):
    z=df.sort_values(['bpp','psnr'],ascending=[True,False]);x=[];y=[]
    for r in z.itertuples():
        if not y or r.psnr>y[-1]+1e-10:
            if x and np.log(r.bpp)<=x[-1]+1e-12:continue
            x.append(np.log(r.bpp));y.append(r.psnr)
    return np.array(x),np.array(y)

def difference(x1,y1,x2,y2):
    if min(len(x1),len(x2))<2:return float('nan')
    lo=max(x1[0],x2[0]);hi=min(x1[-1],x2[-1])
    if hi-lo<=1e-8:return float('nan')
    grid=np.unique(np.r_[lo,hi,x1[(x1>lo)&(x1<hi)],x2[(x2>lo)&(x2<hi)]])
    delta=np.interp(grid,x2,y2)-np.interp(grid,x1,y1)
    return float(np.trapezoid(delta,grid)/(hi-lo))

def compare(x):
    base=x[x.variant=='base'];out=[];curves=[];preset_rows=[]
    for k in x.variant.unique():
        v=x[x.variant==k];p=v.merge(base,on=['image','preset'],suffixes=('_v','_b'),validate='one_to_one')
        if not len(p):continue
        rate=p.bytes_v<=p.bytes_b;quality=p.mse_v<=p.mse_b+1e-10
        rd=rate&quality&((p.bytes_v<p.bytes_b)|(p.mse_v<p.mse_b-1e-10))
        rd_loss=(p.bytes_v>=p.bytes_b)&(p.mse_v>=p.mse_b-1e-10)&((p.bytes_v>p.bytes_b)|(p.mse_v>p.mse_b+1e-10))
        pareto=rate&quality&(p.encode_ms_v<=p.encode_ms_b)&(p.decode_ms_v<=p.decode_ms_b)&(rd|(p.encode_ms_v<p.encode_ms_b)|(p.decode_ms_v<p.decode_ms_b))
        for image,sub in v.groupby('image'):
            x1,y1=frontier(base[base.image==image]);x2,y2=frontier(sub)
            delta=difference(x1,y1,x2,y2);lograte=difference(y1,x1,y2,x2)
            curves.append(dict(variant=k,image=image,matched_psnr_db=delta,matched_log_rate=lograte,matched_rate_percent=np.expm1(lograte)*100))
        cv=pd.DataFrame([r for r in curves if r['variant']==k]);row=dict(variant=k,n=len(p),rd_wins=int(rd.sum()),rd_losses=int(rd_loss.sum()),pareto_wins=int(pareto.sum()),smaller=int((p.bytes_v<p.bytes_b).sum()),better_mse=int((p.mse_v<p.mse_b-1e-10).sum()),same_pixels=int(p.identical_pixels_v.sum()),same_bytes=int(p.identical_bytes_v.sum()),faster_encode=int((p.encode_ms_v<p.encode_ms_b).sum()),faster_decode=int((p.decode_ms_v<p.decode_ms_b).sum()),matched_images=int(cv.matched_psnr_db.notna().sum()),matched_psnr_db=cv.matched_psnr_db.mean(),matched_rate_percent=np.expm1(cv.matched_log_rate.mean())*100,matched_rate_images=int(cv.matched_log_rate.notna().sum()))
        for m in METRICS:row[m]=p[m+'_v'].mean();row[m+'_base']=p[m+'_b'].mean();row[m+'_paired_percent']=(p[m+'_v']/p[m+'_b']-1).mean()*100
        row['psnr_delta_db']=(p.psnr_v-p.psnr_b).mean()
        for pre,s in p.groupby('preset'):
            r=dict(variant=k,preset=pre,n=len(s))
            for m in METRICS:r[m]=s[m+'_v'].mean();r[m+'_base']=s[m+'_b'].mean();r[m+'_paired_percent']=(s[m+'_v']/s[m+'_b']-1).mean()*100
            r['psnr_delta_db']=(s.psnr_v-s.psnr_b).mean();preset_rows.append(r)
        out.append(row)
    return pd.DataFrame(out),pd.DataFrame(curves),pd.DataFrame(preset_rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--prefix',required=True);a=p.parse_args();x=pd.read_csv(a.csv)
    s,c,p=compare(x);s.to_csv(a.prefix+'_summary.csv',index=False);c.to_csv(a.prefix+'_matched.csv',index=False);p.to_csv(a.prefix+'_presets.csv',index=False)
    print(s[['variant','n','rd_wins','rd_losses','pareto_wins','faster_encode','same_pixels','matched_images','matched_psnr_db','matched_rate_percent','bytes_paired_percent','encode_ms_paired_percent','decode_ms_paired_percent']].round(3).to_string(index=False))
if __name__=='__main__':main()
