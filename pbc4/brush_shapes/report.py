"""Generate offline RD dashboard with exact, byte-budget matched native images."""
import csv,hashlib,json,math,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageOps
import codec_shapes as shapes
import macro
from rd_sweep import decode_point

NAMES=("googlewiki.png","flower.jpg","coast.jpg","cat.jpg","seagull.jpg")
PRESETS=("compression","balanced","quality","high_quality")
OLD=Path("rd4/run");BRUSH=Path("brush4/run");RUN=Path("shape4/run");OUT=Path("shape4/report")
CONTROL="macro-fovea_full-budget"
LABELS={
 CONTROL:("Foveated + learned base budget","#edaa46"),
 "macro-fovea_full-0.45":("Foveated, fixed 45% base","#d694e9"),
 "shape-straight":("Straight tapered ribbon","#d9885a"),
 "shape-curved":("Curved ribbon","#ed7790"),
 "shape-stencil":("Soft irregular stencil","#80c6d9"),
 "shape-router":("Shape router","#e0ce74"),
 "macro-palette_full-0.45-learned":("Learned brush priority","#b78feb"),
 "macro-guided-0.45":("Canvas-guided brush","#83a7a5"),
 "macro-palette_full-0.45":("Rectangular palette brush","#b0b9ba"),
 "macro-base-1.00":("Initialization only","#808c97"),
 "PBC3.1":("PBC3.1","#80baff"),
 "JPEG":("JPEG","#ba9cdf"),
 "AVIF":("AVIF","#69d6a5"),
 "wavelet":("4.0 wavelet prototype (retired)","#9fa8b5")
}

def read():
    old=json.loads((OLD/"rows.json").read_text());prev=json.loads((BRUSH/"all_results.json").read_text());new=json.loads((RUN/"rows.json").read_text())
    rows=[]
    for r in old:
        if r["psnr"] is None:continue
        if r["codec"]=="PBC4.0" and r["params"]["base_only"]:continue
        rows.append(dict(r,series="wavelet" if r["codec"]=="PBC4.0" else r["codec"],root=str(OLD),file=r["stream"],preset=r["setting"]))
    for r in prev:
        if r["status"]!="ok":continue
        if r["setting"] in LABELS:rows.append(dict(r,series=r["setting"],root=str(BRUSH),file=r["path"]))
    for r in new:
        if r["status"]!="ok":continue
        rows.append(dict(r,series=CONTROL if r["setting"]=="shape-control" else r["setting"],root=str(RUN),file=r["path"]))
    return rows,new

def select(rows):
    anchor={(r["image"],r["preset"]):r for r in rows if r["series"]==CONTROL and r["preset"] in PRESETS}
    base={(r["image"],r["preset"]):r for r in rows if r["series"]=="PBC3.1" and r["preset"] in PRESETS}
    score=[]
    for s in LABELS:
        d={(r["image"],r["preset"]):r for r in rows if r["series"]==s and (r["image"],r["preset"]) in anchor}
        if len(d)!=len(anchor) or not s.startswith(("macro","shape")):continue
        a=[d[k]["psnr"]-anchor[k]["psnr"] for k in anchor]
        ss=[d[k]["ssim1024"]-anchor[k]["ssim1024"] for k in anchor]
        b=[d[k]["psnr"]-base[k]["psnr"] for k in anchor]
        score.append(dict(series=s,name=LABELS[s][0],n=len(a),delta=float(np.mean(a)),ssim_delta=float(np.mean(ss)),wins=sum(v>1e-8 for v in a),vs31=float(np.mean(b)),wins31=sum(v>0 for v in b),mean_budget_pct=float(np.mean([100*d[k]["bytes"]/anchor[k]["bytes"] for k in anchor]))))
    return sorted(score,key=lambda r:r["delta"],reverse=True)

def native_asset(r):
    path=Path(r["root"])/r["file"]
    tag=f"{Path(r['image']).stem}-{hashlib.sha256(str(path).encode()).hexdigest()[:12]}.webp"
    dest=OUT/"images"/tag
    if not dest.exists():
        p=Path("brush4/visuals/images")/tag
        if p.exists():shutil.copyfile(p,dest)
        else:
            b=path.read_bytes()
            if hashlib.sha256(b).hexdigest()!=r["sha256"]:raise ValueError("stream hash "+str(path))
            if r["root"]==str(OLD):im=np.asarray(decode_point(b,r["codec"]))
            elif r["series"]=="PBC3.1":im=np.asarray(decode_point(b,"PBC3.1"))
            elif r["series"].startswith("shape-"):im=shapes.decode(b)
            else:im=macro.decode(b,fast_path=True)
            Image.fromarray(im).save(dest,format="WEBP",lossless=True,method=1,exact=True)
        a=np.asarray(Image.open(dest).convert("RGB"))
        if hashlib.sha256(a.tobytes()).hexdigest()!=r["rgb_sha256"]:raise ValueError("pixel hash "+str(dest))
    return f"images/{tag}"

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/"images").mkdir(exist_ok=True)
    rows,new=read();scores=select(rows);chosen=scores[0]["series"]
    print("ranking",scores,flush=True)
    (RUN/"summary.json").write_text(json.dumps(dict(current=chosen,ranking=scores),indent=2))
    case_jobs=[];assets={}
    for name in NAMES:
        rr=[r for r in rows if r["image"]==name];b=[r for r in rr if r["series"]=="PBC3.1" and r["preset"] in PRESETS]
        source=f"images/{Path(name).stem}-source.webp"
        shutil.copyfile(Path("brush4/visuals")/source,OUT/source)
        a=np.asarray(Image.open(OUT/source).convert("RGB"));orig=np.asarray(ImageOps.exif_transpose(Image.open(Path("data")/name)).convert("RGB"))
        if not np.array_equal(a,orig):raise ValueError("source mismatch")
        h,w=a.shape[:2]
        anchors=[(r["preset"],r["bytes"],r) for r in b]
        for p in ("extreme","extended2x","extended4x"):
            r=next((r for r in rr if r["series"]==chosen and r["preset"]==p),None)
            if r is not None:anchors.append((p,r["target_bytes"],None))
        for p,target,baseline in sorted(anchors,key=lambda v:v[1]):
            items=[dict(label="Source · exact RGB pixels",path=source,metrics=None,series="source")]
            sel=[]
            if baseline:sel.append(baseline)
            for s in dict.fromkeys([chosen,CONTROL,"macro-fovea_full-0.45"]+([f"shape-{v}" for v in shapes.VARIANTS] if p=="compression" else ["shape-router"] if p=="high_quality" else ["shape-straight","shape-router","shape-stencil"] if p=="extended2x" and name=="coast.jpg" else ["shape-straight","shape-router"] if p=="extended2x" and name=="flower.jpg" else ["shape-router"] if p=="extended4x" and name=="googlewiki.png" else [])):
                r=next((r for r in rr if r["series"]==s and r["preset"]==p),None)
                if r:sel.append(r)
            if name in NAMES[:3]:
                for codec in ("JPEG","AVIF"):
                    pts=[r for r in rr if r["series"]==codec]
                    if pts:sel.append(min(pts,key=lambda r:abs(math.log(r["bytes"]/target))))
            for r in sel:
                k=(r["root"],r["file"]);assets[k]=r
                label=LABELS[r["series"]][0]
                if r["series"]==chosen:label="Current PBC4 · "+label
                elif r["series"] in ("JPEG","AVIF"):label+=" · "+r["setting"]
                d=100*(r["bytes"]/target-1)
                items.append(dict(label=f"{label} ({d:+.1f}% bytes vs target)",key=k,series=r["series"],metrics={x:r[x] for x in ("bytes","bpp","psnr","ssim1024")}))
            right=next((i for i,v in enumerate(items) if v["series"]==chosen),1)
            left=next((i for i,v in enumerate(items) if v["series"]=="PBC3.1"),next((i for i,v in enumerate(items) if v["series"]=="AVIF"),0))
            case_jobs.append(dict(label=f"{name} · {p.replace('_',' ').title()} · {target*8/w/h:.5g} bpp",image=name,preset=p,target=target,bpp=target*8/w/h,width=w,height=h,items=items,left=left,right=right))
    # Decode and verify each unique full-resolution asset, prior files reused byte-for-byte.
    print("visual cases",len(case_jobs),"unique assets",len(assets),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        paths={}
        for i,(k,path) in enumerate(zip(assets,pool.map(native_asset,assets.values())),1):
            paths[k]=path
            if i%10==0:print("verified image assets",i,flush=True)
    for c in case_jobs:
        for i in c["items"]:
            if "key" in i:i["path"]=paths[i.pop("key")]
    plot=[]
    for r in rows:
        plot.append({k:r[k] for k in ("image","series","preset","setting","bytes","bpp","psnr","ssim1024")})
    data=dict(images=list(NAMES),labels=LABELS,chosen=chosen,scores=scores,points=plot,cases=case_jobs,measurements=len(new),errors=sum(r["status"]!="ok" for r in new))
    if (RUN/"timing.json").exists():data["timing"]=json.load(open(RUN/"timing.json"))
    (OUT/"report_data.json").write_text(json.dumps(data,indent=2))
    # Keep measured points, not paper claims; portable code generated against the same source viewer.
    template=Path(__file__).with_name("viewer_template.html").read_text()
    template=template.replace("<title>PBC — Full-resolution comparison</title>","<title>PBC4-A · Brush geometry research</title>")
    template=template.replace("</style>",Path(__file__).with_name("dashboard.css").read_text()+"\n</style>")
    template=template.replace("<header><h1>PBC / Image comparison</h1><span id=\"dimensions\" class=\"dim\"></span></header>",Path(__file__).with_name("dashboard.html").read_text())
    template=template.replace("['Y SSIM',m.ssim1024.toFixed(4)]","['RGB SSIM',m.ssim1024.toFixed(4)]")
    template=template.replace("__DATA__",json.dumps(case_jobs,separators=(",",":")).replace("</","<\\/"))
    template=template.replace("changeCase();\n</script>","selector.value=DATA.findIndex(c=>c.image==='googlewiki.png'&&c.preset==='compression');\nconst RESEARCH="+json.dumps({k:v for k,v in data.items() if k!="cases"},separators=(",",":")).replace("</","<\\/")+";\n"+Path(__file__).with_name("dashboard.js").read_text()+"\ndocument.getElementById('startupStatus').hidden=true;\nchangeCase();\n</script>")
    template=template.replace("<script>","<script>\n(() => {\n'use strict';\ntry {").replace("</script>","} catch (error) {\nconst status=document.getElementById('startupStatus');\nstatus.hidden=false;status.textContent='Report initialization failed: '+error.message;\nconsole.error(error);\n}\n})();\n</script>")
    (OUT/"index.html").write_text(template)
    fields=["image","series","preset","setting","bytes","bpp","psnr","ssim1024"]
    with (OUT/"all_RD_points.csv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(plot)
    shutil.copy(RUN/"rows.json",OUT/"shape_measurements.json")
    shutil.copy(RUN/"summary.json",OUT/"summary.json")
    if (RUN/"timing.json").exists():shutil.copy(RUN/"timing.json",OUT/"timing.json")
    (OUT/"README.txt").write_text("Extract all files, open index.html in a web browser. No internet or dependencies needed. The report's image assets are full native RGB pixels, independently verified against original/decoded hashes. Charts use observed non-dominated points of each individual configuration. No interpolation used for scoring; comparison uses same target byte budget for brushes and nearest actual bitrate for JPEG/AVIF. Source images are familiar development images excluded from the tiny training set, not an external validation set. PSNR native RGB; SSIM RGB downscaled to 1024px maximum dimension. Cat and Seagull lack prior conventional codec sweeps and have sparser PBC3.1 coverage. Raw logs include exploratory encode/decode timings measured under parallel load; separate serial warm decode timings if available.\n")
    print("finished report",len(plot),"points",flush=True)
if __name__=="__main__":main()
