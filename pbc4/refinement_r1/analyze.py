import json,math
from pathlib import Path
import numpy as np
from collections import defaultdict

def curve(rows):
    seen=[];q=-float("inf")
    for r in sorted(rows,key=lambda a:(a["bytes"],-a["psnr"])):
        if r["psnr"]>q:
            seen.append((r["psnr"],math.log(r["bytes"])));q=r["psnr"]
    return np.array(seen)

def matched_rate(a,b):
    ca,cb=curve(a),curve(b)
    if len(ca)<2 or len(cb)<2:return None
    lo=max(ca[0,0],cb[0,0]);hi=min(ca[-1,0],cb[-1,0])
    if hi<=lo:return None
    knots=np.unique(np.r_[lo,hi,ca[(ca[:,0]>lo)&(ca[:,0]<hi),0],cb[(cb[:,0]>lo)&(cb[:,0]<hi),0]])
    delta=np.interp(knots,ca[:,0],ca[:,1])-np.interp(knots,cb[:,0],cb[:,1])
    return dict(percent=100*np.expm1(np.trapezoid(delta,knots)/(hi-lo)),low_psnr=lo,high_psnr=hi)

def main():
    root=Path("refine4/run")
    rows=[r for r in json.loads((root/"rows.json").read_text()) if "psnr" in r]
    if (root/"refreshed.json").exists():
        fresh={(r["image"],r["codec"],r["variant"]):r for r in json.loads((root/"refreshed.json").read_text())}
        rows=[fresh.get((r["image"],r["codec"],r["variant"]),r) for r in rows]
    d=defaultdict(list)
    for r in rows:d[r["image"],r["codec"]].append(r)
    result=[]
    codes=sorted(set(r["codec"] for r in rows if r["codec"].startswith("PBC4")))
    for c in codes:
        a=[]
        for name in sorted(set(r["image"] for r in rows)):
            selected=d[name,c]
            if not selected:continue
            base=d[name,"PBC3"];old=d[name,"PBC4A"]
            bm={r["variant"]:r for r in base};om={r["variant"]:r for r in old}
            pts=[]
            for r in selected:
                if r["variant"] not in bm or r["variant"] not in om:continue
                b=bm[r["variant"]];o=om[r["variant"]]
                pts.append(dict(preset=r["variant"],vs_31=r["psnr"]-b["psnr"],vs_prior=r["psnr"]-o["psnr"],ssim_vs_31=r["ssim1024"]-b["ssim1024"],ssim_vs_prior=r["ssim1024"]-o["ssim1024"],enc_vs_31=r["encode_seconds"]/b["encode_seconds"],dec_vs_31=r["decode_seconds"]/b["decode_seconds"],enc_vs_prior=r["encode_seconds"]/o["encode_seconds"],dec_vs_prior=r["decode_seconds"]/o["decode_seconds"]))
            a.append(dict(image=name,points=pts,matched_rate_31=matched_rate(selected,base),matched_rate_prior=matched_rate(selected,old)))
        pts=[p for r in a for p in r["points"]]
        summary=dict(codec=c,points=len(pts),mean_psnr_vs_31=float(np.mean([p["vs_31"] for p in pts])),mean_psnr_vs_prior=float(np.mean([p["vs_prior"] for p in pts])),wins_31=sum(p["vs_31"]>0 for p in pts),wins_prior=sum(p["vs_prior"]>0 for p in pts),median_enc_vs_31=float(np.median([p["enc_vs_31"] for p in pts])),median_dec_vs_31=float(np.median([p["dec_vs_31"] for p in pts])),median_enc_vs_prior=float(np.median([p["enc_vs_prior"] for p in pts])),median_dec_vs_prior=float(np.median([p["dec_vs_prior"] for p in pts])),mean_rate_31=float(np.mean([r["matched_rate_31"]["percent"] for r in a if r["matched_rate_31"]])),mean_rate_prior=float(np.mean([r["matched_rate_prior"]["percent"] for r in a if r["matched_rate_prior"]])))
        print(summary)
        result.append(dict(summary=summary,images=a))
    (root/"summary.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
