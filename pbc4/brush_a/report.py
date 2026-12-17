"""Lossless native-resolution comparison, measured RD curves, and compact logs."""
import csv,hashlib,json,math,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import LogLocator,FuncFormatter,NullFormatter
from rd_sweep import decode_point
from bench import metrics
import codec,macro
from timing import load_all

RUN=Path("brush4/run");OLD=Path("rd4/run");OUT=Path("brush4/visuals")
NAMES=("googlewiki.png","flower.jpg","coast.jpg","cat.jpg","seagull.jpg")
PRESETS=("compression","balanced","quality","high_quality")
SERIES={"PBC3.1":"#29778e","Wavelet pass 1":"#bd7837","JPEG":"#8a6ca7","AVIF":"#298544","Foveated .45":"#e45166","Learned ranking":"#be509f","Learned base budget":"#131c2c","Base only":"#8b8b8b","Best tested painted":"#dc9f16"}


def frontier(r,k):
    result=[];best=-float("inf")
    for x in sorted(r,key=lambda x:(x["bytes"],-x[k])):
        if x[k]>best:
            result.append(x);best=x[k]
    return result


def chart(rows,old,key):
    fig,axes=plt.subplots(3,2,figsize=(15,12),layout="constrained")
    fig.suptitle("PBC4-A · native-resolution painting vs PBC3.1 and conventional codecs",fontsize=17,fontweight="bold")
    for i,name in enumerate(NAMES[:3]):
        rr=[r for r in rows if r["image"]==name]
        ro=[r for r in old if r["image"]==name and r[key] is not None]
        anchors=[r for r in ro if r["codec"]=="PBC3.1" and r["canonical"]]
        group={c:[r for r in ro if r["codec"]==c] for c in ("PBC3.1","JPEG","AVIF")}
        group["Wavelet pass 1"]=[r for r in ro if r["codec"]=="PBC4.0"]
        group["Foveated .45"]=[r for r in rr if r["setting"]=="macro-fovea_full-0.45"]
        group["Learned ranking"]=[r for r in rr if r["setting"]=="macro-palette_full-0.45-learned"]
        group["Learned base budget"]=[r for r in rr if r["setting"]=="macro-fovea_full-budget"]
        group["Base only"]=[r for r in rr if r["setting"]=="macro-base-1.00"]
        group["Best tested painted"]=[r for r in rr if r["variant"]!="base"]
        for j,ax in enumerate(axes[i]):
            for label,rs in group.items():
                if not rs:continue
                fs=frontier(rs,key)
                new=label in ("Foveated .45","Learned ranking","Learned base budget","Base only","Best tested painted")
                style="--" if label in ("Base only","Best tested painted") else "-"
                ax.plot([x["bpp"] for x in fs],[x[key] for x in fs],color=SERIES[label],label=label,ls=style,lw=2 if new else 1.4,marker="o" if new else ".",ms=4 if new else 2.5,alpha=1 if new else .75)
            ax.scatter([r["bpp"] for r in anchors],[r[key] for r in anchors],marker="*",s=105,color=SERIES["PBC3.1"],edgecolor="white",linewidth=.5,zorder=6)
            ax.set_xscale("log");ax.grid(alpha=.22);ax.set_xlabel("Complete bitstream (bits/pixel)")
            ax.set_ylabel("Native RGB PSNR (dB)" if key=="psnr" else "RGB SSIM (≤1024px)")
            ax.spines[["top","right"]].set_visible(False)
            if j==1:
                lo=min(r["bpp"] for r in anchors)*.7;hi=max(r["bpp"] for r in anchors)*1.5
                ax.set_xlim(lo,hi);xs=[r[key] for r in rr+ro if r[key] is not None and lo<=r["bpp"]<=hi]
                if xs:
                    mn,mx=min(xs),max(xs);pad=max(.05*(mx-mn),.2 if key=="psnr" else .003)
                    ax.set_ylim(mn-pad,mx+pad)
                ax.set_title(f"{name} · 3.1 preset range",loc="left",fontweight="bold")
                for a,p in zip(anchors,("C","B","Q","HQ")):
                    ax.annotate(p,(a["bpp"],a[key]),xytext=(4,-12),textcoords="offset points",fontsize=8,color=SERIES["PBC3.1"])
                ax.xaxis.set_major_locator(LogLocator(base=10,subs=(1,2,3,5)))
            else:ax.set_title(f"{name} · full measured range",loc="left",fontweight="bold")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.3g}"));ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0,0].legend(fontsize=8,loc="upper left",ncol=2)
    return fig


def native_webp(im,path,sha=None):
    if not path.exists():
        Image.fromarray(im).save(path,format="WEBP",lossless=True,method=1,exact=True)
    dec=np.asarray(Image.open(path).convert("RGB"))
    if not np.array_equal(dec,im):raise ValueError(f"lossless output mismatch {path}")
    if sha and hashlib.sha256(dec.tobytes()).hexdigest()!=sha:raise ValueError(f"measured pixel mismatch {path}")


def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/"images").mkdir(exist_ok=True)
    rows=load_all();old=json.load(open(OLD/"rows.json"))
    for r in rows:
        path=RUN/r["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"]:raise ValueError("stream hash mismatch")
        if r["family"]=="small":
            r["stats"]["brushes_in_stream"]=codec.record_counts(path.read_bytes())
    # Keep compact metrics separate from per-brush event provenance.
    (RUN/"all_results.json").write_text(json.dumps(rows,indent=2))
    csvrows=[{**{k:v for k,v in r.items() if k!="stats"},"base_bytes":r.get("stats",{}).get("base_bytes"),"brushes":r.get("stats",{}).get("brushes_in_stream",r.get("stats",{}).get("brushes"))} for r in rows]
    fields=sorted(set().union(*(r.keys() for r in csvrows)))
    with (OUT/"results.csv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(csvrows)
    with PdfPages(OUT/"RD_curves.pdf") as pdf:
        for k in ("psnr","ssim1024"):
            fig=chart(rows,old,k);pdf.savefig(fig);fig.savefig(OUT/f"RD_{k}.png",dpi=165);plt.close(fig)
    cache={};cases=[];sources=[]
    def src_item(name,src):
        p=f"images/{Path(name).stem}-source.webp"
        native_webp(src,OUT/p)
        return dict(label="Source · exact RGB pixels",path=p,metrics=None)
    def item(r,base,old_row=False,label=None):
        stream=(OLD/r["stream"]) if old_row else RUN/r["path"]
        k=str(stream)
        if k not in cache:
            b=stream.read_bytes()
            if old_row:im=np.asarray(decode_point(b,r["codec"]))
            elif r["family"]=="PBC3.1":im=np.asarray(decode_point(b,"PBC3.1"))
            else:im=(macro if r["family"]=="macro" else codec).decode(b)
            filename=f"{Path(r['image']).stem}-{hashlib.sha256(k.encode()).hexdigest()[:12]}.webp"
            p=f"images/{filename}"
            native_webp(im,OUT/p,r["rgb_sha256"]);cache[k]=p
        d=100*(r["bytes"]/base["bytes"]-1)
        if label is None:label=(r["codec"]+" · "+r["setting"]) if old_row else r["setting"]
        return dict(label=f"{label} ({d:+.1f}% bytes vs anchor)",path=cache[k],metrics={x:r[x] for x in ("bytes","bpp","psnr","ssim1024")})
    for name in NAMES:
        src=np.array(ImageOps.exif_transpose(Image.open(Path("data")/name)).convert("RGB"));h,w=src.shape[:2]
        sources.append(dict(name=name,width=w,height=h,file_sha256=hashlib.sha256((Path("data")/name).read_bytes()).hexdigest(),rgb_sha256=hashlib.sha256(src.tobytes()).hexdigest()))
        source=src_item(name,src)
        rr=[r for r in rows if r["image"]==name];ro=[r for r in old if r["image"]==name]
        for preset in PRESETS:
            anchor=next((r for r in ro if r["codec"]=="PBC3.1" and r["setting"]==preset),None)
            old_row=anchor is not None
            if anchor is None:anchor=next((r for r in rr if r["family"]=="PBC3.1" and r["preset"]==preset),None)
            if anchor is None:continue
            pts=[r for r in rr if r["preset"]==preset and r["family"]=="macro" and r["variant"]!="base"]
            if not pts:continue
            # Keep fixed policies visible; the optimistic measured best is explicitly labelled.
            best=max(pts,key=lambda r:r["psnr"])
            items=[source,item(anchor,anchor,old_row,label="PBC3.1 preset"),item(best,anchor,label="Best tested painted · "+best["setting"])]
            for tag,label in (("macro-fovea_full-0.45","Foveated brush"),("macro-palette_full-0.45-learned","Learned priority"),("macro-fovea_full-budget","Learned init budget"),("macro-guided-0.45","Canvas-guided brush"),("macro-base-1.00","Base only control")):
                rec=next((r for r in rr if r["preset"]==preset and r["setting"]==tag),None)
                if rec and rec["path"]!=best["path"]:items.append(item(rec,anchor,label=label))
            if ro:
                for c in ("PBC4.0","JPEG","AVIF"):
                    pts2=[r for r in ro if r["codec"]==c and r["psnr"] is not None and (c!="PBC4.0" or not r["params"]["base_only"])]
                    if pts2:items.append(item(min(pts2,key=lambda r:abs(math.log(r["bytes"]/anchor["bytes"]))),anchor,True))
            cases.append(dict(label=f"{name} · {preset.replace('_',' ').title()} · {anchor['bpp']:.5f} bpp",width=w,height=h,items=items,left=1,right=2))
            if preset=="compression" and name in NAMES[:3]:
                # Show actual stream prefixes and the recorded support of genuine brush operations.
                b=(RUN/best["path"]).read_bytes()
                _,i,_=macro._base_decode(b,w,h);ends=[i]
                while i<len(b):
                    *_,n=macro.BRUSH.unpack_from(b,i);i+=macro.BRUSH.size+n;ends.append(i)
                progress=[source]
                for label,end in (("Actual initialization prefix",ends[0]),("First brush",ends[min(1,len(ends)-1)]),("Half the brush operations",ends[len(ends)//2]),("Completed stream",ends[-1])):
                    p=f"images/{Path(name).stem}-progress-{end}.webp"
                    im=macro.decode(b[:end]);native_webp(im,OUT/p)
                    psnr,mse,ss=metrics(src,im)
                    progress.append(dict(label=f"{label} · {end:,} bytes",path=p,metrics=dict(bytes=end,bpp=end*8/(w*h),psnr=psnr,ssim1024=ss)))
                overlay=Image.fromarray(src.copy());draw=ImageDraw.Draw(overlay,"RGBA")
                for j,e in enumerate(best["stats"]["events"]):
                    if e["channel"]!=0:continue
                    box=(e["x"],e["y"],e["x"]+e["w"]-1,e["y"]+e["h"]-1)
                    draw.rectangle(box,outline=(255,185,65,215),width=max(2,w//700),fill=(255,185,65,15))
                    draw.text((e["x"]+3,e["y"]+3),str(j+1),fill=(255,255,255,255))
                p=f"images/{Path(name).stem}-brush-support.webp";native_webp(np.array(overlay),OUT/p)
                progress.append(dict(label="Luma brush bounding boxes (illustration)",path=p,metrics=None))
                cases.append(dict(label=f"{name} · actual painting progression",width=w,height=h,items=progress,left=1,right=len(progress)-2))
        if ro:
            for preset in ("extended4x","native0.4bpp"):
                pts=[r for r in rr if r["preset"]==preset and r["family"]=="macro"]
                if not pts:continue
                best=max(pts,key=lambda r:r["psnr"])
                items=[source,item(best,best,label="Best measured painted · "+best["setting"])]
                for c in ("PBC4.0","JPEG","AVIF"):
                    p2=[r for r in ro if r["codec"]==c and r["psnr"] is not None and (c!="PBC4.0" or not r["params"]["base_only"])]
                    if p2:items.append(item(min(p2,key=lambda r:abs(math.log(r["bytes"]/best["bytes"]))),best,True))
                cases.append(dict(label=f"{name} · {preset} · {best['bpp']:.3f} bpp",width=w,height=h,items=items,left=1,right=4))
        print("viewer",name,len(cases),flush=True)
    template=Path("research32/viewer_template.html").read_text().replace("PBC / Image comparison","PBC4-A · native painting comparison").replace("['Y SSIM',m.ssim1024.toFixed(4)]","['RGB SSIM (1024px)',m.ssim1024.toFixed(4)]").replace('<span id="dimensions" class="dim"></span>','<span id="dimensions" class="dim"></span><a href="RD_curves.pdf" style="color:#83b9fc">RD curves (PDF)</a>')
    (OUT/"index.html").write_text(template.replace("__DATA__",json.dumps(cases).replace("</","<\\/")))
    (OUT/"manifest.json").write_text(json.dumps(cases,indent=2))
    (OUT/"sources.json").write_text(json.dumps(sources,indent=2))
    shutil.copy(RUN/"all_results.json",OUT/"all_results.json")
    for fn in ("training.json","budget.json"):
        shutil.copy(Path("brush4/learned")/fn,OUT/fn)
    if (RUN/"timing.json").exists():shutil.copy(RUN/"timing.json",OUT/"timing.json")
    (OUT/"README.txt").write_text("Extract the entire archive then open index.html. All displayed images are independently verified, full-resolution lossless WebP (not compressed previews). The source, 3.1 baseline, best measured painted candidate, fixed foveated, learned ranker/budget, guide and base controls are selectable where available. Best tested is an optimistic per-point selection, not a fixed codec. JPEG/AVIF/wavelet use nearest actual rate; labels disclose byte gaps. Actual painting progression cases are prefixes of the same stream; support overlay is an illustration, not a reconstruction. PSNR is native RGB, SSIM RGB downscaled to <=1024px; concurrent encode timings are exploratory, timing.json is a separate serial warm decode test. Chart curves are observed Pareto envelopes, not extrapolated. Original PBC3.1 and conventional curves are the prior frozen RD experiment.\n")
    print("Final cases",len(cases),"measurements",len(rows),flush=True)

if __name__=="__main__":main()
