"""Generate log-bpp RD plots and full-resolution, rate-anchored A/B viewer."""
import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import LogLocator, FuncFormatter
import numpy as np
from PIL import Image,ImageOps
from rd_sweep import IMAGES,PRESETS,decode_point

COLORS={"PBC3.1":"#1d7793","PBC4.0":"#cf5a30","JPEG":"#7861ae","AVIF":"#2d8d4a"}
MARKERS={"PBC3.1":"s","PBC4.0":"o","JPEG":"^","AVIF":"D"}

def frontier(rows,key):
    by_rate={}
    for r in rows:
        if r[key] is not None and (r["bytes"] not in by_rate or r[key]>by_rate[r["bytes"]][key]):
            by_rate[r["bytes"]]=r
    out=[]
    best=-float("inf")
    for r in sorted(by_rate.values(),key=lambda x:x["bytes"]):
        if r[key]>best:
            out.append(r);best=r[key]
    return out

def chart(rows,key):
    fig,axes=plt.subplots(3,2,figsize=(14.5,12.0),layout="constrained")
    fig.suptitle("PBC 3.1 vs PBC 4.0 · native-resolution rate–distortion",fontsize=20,fontweight="bold")
    for n,name in enumerate(IMAGES):
        rr=[r for r in rows if r["image"]==name]
        official=[r for r in rr if r["codec"]=="PBC3.1" and r["canonical"]]
        for j,ax in enumerate(axes[n]):
            for codec,color in COLORS.items():
                points=[r for r in rr if r["codec"]==codec and r[key] is not None]
                f=frontier(points,key)
                ax.scatter([r["bpp"] for r in points],[r[key] for r in points],s=11,alpha=.27,
                           color=color,marker=MARKERS[codec],linewidths=0)
                ax.plot([r["bpp"] for r in f],[r[key] for r in f],color=color,lw=2.2,
                    marker=MARKERS[codec],markersize=3.0,label=codec if codec!="AVIF" else "AVIF (1.3 / 1.4 envelope)")
            ax.scatter([r["bpp"] for r in official],[r[key] for r in official],color=COLORS["PBC3.1"],
                marker="*",edgecolor="white",linewidth=.65,s=105,zorder=5,label="3.1 shipped presets")
            ll=[r for r in rr if r["codec"]=="PBC4.0" and r["params"]["base_only"]]
            ax.scatter([r["bpp"] for r in ll],[r[key] for r in ll],facecolor="none",edgecolor=COLORS["PBC4.0"],
                s=25,lw=.75,alpha=.55,label="4.0 LL-only")
            ax.set_xscale("log")
            ax.grid(True,which="major",color="#d9dde1",lw=.8)
            ax.grid(True,which="minor",axis="x",color="#ebedef",lw=.5)
            ax.set_axisbelow(True)
            ax.set_xlabel("Bits per original pixel (log scale)")
            ax.set_ylabel("RGB PSNR (dB)" if key=="psnr" else "RGB SSIM (1024px proxy)")
            if j==0:
                lo=min(r["bpp"] for r in rr)*.8;hi=max(r["bpp"] for r in rr)*1.3
                ax.set_xlim(lo,hi)
                ax.set_title(f"{name} · {rr[0]['width']*rr[0]['height']/1e6:.2f} MP — full range",loc="left",fontweight="bold",fontsize=12)
                if key=="psnr":
                    lossless=next(r for r in rr if r["codec"]=="PBC4.0" and r["psnr"] is None)
                    ax.axvline(lossless["bpp"],color=COLORS["PBC4.0"],ls=":",lw=1,alpha=.8)
                    ax.annotate(f"4.0 lossless\n{lossless['bpp']:.2f} bpp",xy=(lossless["bpp"],.95),xycoords=("data","axes fraction"),
                        fontsize=8,color=COLORS["PBC4.0"],ha="right",va="top")
            else:
                lo=min(r["bpp"] for r in official)*.55;hi=max(r["bpp"] for r in official)*1.8
                ax.set_xlim(lo,hi)
                subset=[r[key] for r in rr if r[key] is not None and lo<=r["bpp"]<=hi]
                if subset:
                    miny,maxy=min(subset),max(subset);pad=max(.05*(maxy-miny),.2 if key=="psnr" else .003)
                    ax.set_ylim(miny-pad,maxy+pad)
                ax.set_title(f"{name} — PBC3.1 operating range",loc="left",fontweight="bold",fontsize=12)
                for r,lab in zip(official,["C","B","Q","HQ"]):
                    ax.annotate(lab,(r["bpp"],r[key]),xytext=(5,-10),textcoords="offset points",fontsize=8,
                                color=COLORS["PBC3.1"],fontweight="bold")
                for codec in ("JPEG","AVIF"):
                    floor=min(r["bpp"] for r in rr if r["codec"]==codec)
                    if floor>hi:
                        ax.text(.02,.98 if codec=="JPEG" else .91,f"{codec} native floor: {floor:.4g} bpp (outside zoom)",
                                transform=ax.transAxes,va="top",fontsize=8,color=COLORS[codec])
            if j==1:
                ax.xaxis.set_major_locator(LogLocator(base=10,subs=(1,2,3,5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.3g}"))
            ax.spines[["top","right"]].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    axes[0,0].legend(handles,labels,loc="lower right",framealpha=.95,fontsize=8)
    return fig

def choose_match(rr,a,codec):
    choices=[r for r in rr if r["codec"]==codec and r["psnr"] is not None and
        (codec!="PBC4.0" or not r["params"]["base_only"])]
    # Prefer nearest bytes; the rate gaps are shown directly in the viewer.
    return min(choices,key=lambda r:abs(math.log(r["bytes"]/a["bytes"])))

def make_viewer(rows,root,source_dir,out,template):
    assets=out/"images";assets.mkdir(exist_ok=True)
    records=[]; pairs=[]; files={}
    for name in IMAGES:
        rr=[r for r in rows if r["image"]==name]
        src=ImageOps.exif_transpose(Image.open(source_dir/name)).convert("RGB")
        source_path=f"images/{Path(name).stem}-source.png"
        src.save(out/source_path,compress_level=3)
        items_source=dict(label="Source · original pixels",path=source_path,metrics=None)
        for preset in PRESETS:
            anchor=next(r for r in rr if r["codec"]=="PBC3.1" and r["setting"]==preset)
            result=[anchor]+[choose_match(rr,anchor,c) for c in ("PBC4.0","JPEG","AVIF")]
            items=[items_source]
            for r in result:
                data=(root/r["stream"]).read_bytes()
                if hashlib.sha256(data).hexdigest()!=r["sha256"]:raise ValueError("stream hash mismatch")
                key=r["stream"]
                if key not in files:
                    im=decode_point(data,r["codec"])
                    if hashlib.sha256(np.asarray(im).tobytes()).hexdigest()!=r["rgb_sha256"]:raise ValueError("pixel hash mismatch")
                    path=f"images/{Path(name).stem}-{r['codec'].replace('.','')}-{Path(key).stem}.png"
                    im.save(out/path,compress_level=3)
                    files[key]=path
                pct=100*(r["bytes"]/anchor["bytes"]-1)
                label=f"{r['codec']} · {r['setting']}"+(f" ({pct:+.1f}% bytes vs 3.1)" if r is not anchor else "")
                items.append(dict(label=label,path=files[key],metrics={k:r[k] for k in ("bytes","bpp","psnr","ssim1024")}))
                if r is not anchor:
                    pairs.append(dict(image=name,preset=preset,codec=r["codec"],setting=r["setting"],base_bytes=anchor["bytes"],
                        bytes=r["bytes"],rate_delta_pct=pct,base_psnr=anchor["psnr"],psnr=r["psnr"],psnr_delta=r["psnr"]-anchor["psnr"],
                        base_rgb_ssim1024=anchor["ssim1024"],rgb_ssim1024=r["ssim1024"]))
            records.append(dict(label=f"{name} · {preset.replace('_',' ').title()} · {anchor['bpp']:.5f} bpp",
                width=src.width,height=src.height,items=items,left=1,right=2))
    t=template.read_text()
    t=t.replace("PBC / Image comparison","PBC 3.1 / 4.0 · matched-rate comparison")
    t=t.replace("['Y SSIM',m.ssim1024.toFixed(4)]","['RGB SSIM (1024px)',m.ssim1024.toFixed(4)]")
    t=t.replace('<span id="dimensions" class="dim"></span>','<span id="dimensions" class="dim"></span><a href="RD_curves.pdf" style="color:#83b9fc">RD curves (PDF)</a>')
    t=t.replace("Drag to pan · Scroll to zoom at pointer", "Actual encodes; nearest measured rate, not guaranteed match · Drag to pan · Scroll to zoom at pointer")
    (out/"index.html").write_text(t.replace("__DATA__",json.dumps(records).replace("</","<\\/")))
    (out/"viewer_manifest.json").write_text(json.dumps(records,indent=2))
    (out/"matched_pairs.json").write_text(json.dumps(pairs,indent=2))
    with (out/"matched_pairs.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=pairs[0].keys());w.writeheader();w.writerows(pairs)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--template",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows=json.loads((args.run/"rows.json").read_text())
    with PdfPages(args.out/"RD_curves.pdf") as pdf:
        for key in ("psnr","ssim1024"):
            fig=chart(rows,key);pdf.savefig(fig);fig.savefig(args.out/f"RD_{key}.png",dpi=180);plt.close(fig)
    make_viewer(rows,args.run,args.images,args.out,args.template)
    for f in ("results.csv","metadata.json"):
        shutil.copy2(args.run/f,args.out/f)
    (args.out/"README.txt").write_text("Open index.html after extracting the entire archive. The viewer defaults to PBC3.1 vs PBC4 at each PBC3.1 preset bitrate; JPEG, AVIF and source are selectable. Rates are nearest real measurements, not guaranteed matches; exact bytes and PSNR/SSIM appear in the labels. RD_curves.pdf contains full-range log-bpp and PBC3-range plots for native RGB PSNR and RGB SSIM at <=1024px. Filled curves are measured Pareto points, not predictions. JPEG and AVIF also include 4:4:4 controls on Googlewiki; AVIF is the envelope of libavif 1.3.0/1.4.2 (same 1.4.2 decoder). Stars are the four shipped PBC3.1 presets. LL-only points are legal coarse prefixes, not native detail. Timing is one exploratory concurrent run, not performance validation.\n")
if __name__=="__main__":
    main()
