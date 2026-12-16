"""Pass 1 native-resolution pilot. Run from repository root."""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numba
import numpy as np
from PIL import Image, ImageOps, features, __version__ as pillow_version
from skimage import data
from skimage.metrics import structural_similarity

from pbc4.codec import encode, decode

HPT = ("ratedistortion.png", "googlewiki.png", "flower.jpg", "cat.jpg", "coast.jpg")
QS = (1, 4, 8, 16, 32, 64, 128, 256, 512)
JPEG_Q = (1, 5, 15, 35, 60, 85, 95)
AVIF_Q = (0, 5, 15, 35, 60, 85, 95)


def fixtures(root):
    sources = []
    missing = []
    for name in HPT:
        try:
            path = root / name
            with Image.open(path) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()
            sources.append((name,rgb,hashlib.sha256(path.read_bytes()).hexdigest(),"HPT"))
        except (OSError, ValueError):
            missing.append(name)
    if missing:
        print("Unavailable HPT inputs:",missing,flush=True)
        for name, rgb in (("skimage-astronaut",data.astronaut()),("skimage-coffee",data.coffee()),
                          ("skimage-rocket",data.rocket()),("skimage-chelsea",data.chelsea())):
            sources.append((name,np.asarray(rgb,dtype=np.uint8),None,"skimage fallback"))
        y,x = np.mgrid[:1200,:1600].astype(np.float32)
        r = 95 + 40*np.sin(x/170) + 35*np.cos(y/220)
        g = 120 + 40*np.cos(x/190) + 26*np.sin(y/180)
        b = 150 + 30*np.cos((x+y)/230)
        mask = (x-800)**2 + (y-600)**2 < 250**2
        r[mask],g[mask],b[mask] = 220,55,80
        sources.append(("synthetic-gradient-edge",np.stack((r,g,b),axis=-1).clip(0,255).astype(np.uint8),
                        None,"synthetic fallback"))
    return sources


def mse(a,b):
    if a.shape != b.shape:
        raise ValueError("dimension mismatch")
    s = 0.0
    for i in range(0,a.shape[0],128):
        d = a[i:i+128].astype(np.float32)-b[i:i+128]
        s += np.sum(d*d,dtype=np.float64)
    return s/a.size


def conventional_encode(rgb, codec, q):
    out = io.BytesIO()
    im = Image.fromarray(rgb)
    if codec == "JPEG":
        im.save(out,format="JPEG",quality=q,optimize=True,subsampling=2)
    else:
        im.save(out,format="AVIF",quality=q,speed=8,subsampling="4:2:0",max_threads=1)
    return out.getvalue()


def conventional_decode(stream):
    with Image.open(io.BytesIO(stream)) as im:
        return np.asarray(im.convert("RGB")).copy()


def generate(rgb, codec, q, variant):
    if codec == "PBC4":
        return encode(rgb,q,6,allocation=variant if variant != "base" else "scaled",base_only=variant == "base")
    return conventional_encode(rgb,codec,q)


def timed(rgb, codec, q, variant, repeats):
    times_e,times_d = [],[]
    first = None
    decoder = decode if codec == "PBC4" else conventional_decode
    for _ in range(repeats):
        start = time.perf_counter()
        stream = generate(rgb,codec,q,variant)
        times_e.append(1000*(time.perf_counter()-start))
        start = time.perf_counter()
        recon = decoder(stream)
        times_d.append(1000*(time.perf_counter()-start))
        if first is None:
            first = stream
        elif first != stream:
            raise RuntimeError("non-deterministic encoded stream")
    err = mse(rgb,recon)
    if codec == "PBC4" and q == 1 and variant == "scaled" and err != 0:
        raise RuntimeError("lossless capacity test failed")
    return dict(bytes=len(stream),bpp=8*len(stream)/(rgb.shape[0]*rgb.shape[1]),
                mse=err,psnr=10*math.log10(65025/err) if err else None,
                encode_ms=statistics.median(times_e),decode_ms=statistics.median(times_d),
                stream_sha256=hashlib.sha256(stream).hexdigest(),
                decoded_sha256=hashlib.sha256(recon.tobytes()).hexdigest())


def summarize(rows):
    by_image = {}
    for r in rows:
        by_image.setdefault(r["image"],[]).append(r)
    result = {}
    for name,rr in by_image.items():
        p = [r for r in rr if r["codec"]=="PBC4" and r["variant"]=="scaled" and r["psnr"] is not None]
        item = {}
        for codec in ("JPEG","AVIF"):
            c = [r for r in rr if r["codec"]==codec and r["psnr"] is not None]
            counts = dict(pbc_points=len(p),conventional_points=len(c),pbc_points_dominated=0,
                          pbc_points_dominating_control=0,near_quality_pairs=[])
            for v in p:
                counts["pbc_points_dominated"] += any(b["bytes"]<=v["bytes"] and b["psnr"]>=v["psnr"] and
                    (b["bytes"]<v["bytes"] or b["psnr"]>v["psnr"]) for b in c)
                counts["pbc_points_dominating_control"] += any(v["bytes"]<=b["bytes"] and v["psnr"]>=b["psnr"] and
                    (v["bytes"]<b["bytes"] or v["psnr"]>b["psnr"]) for b in c)
                if c:
                    b = min(c,key=lambda b:abs(b["psnr"]-v["psnr"]))
                    if abs(b["psnr"]-v["psnr"]) <= 0.5:
                        counts["near_quality_pairs"].append(dict(pbc_step=v["q"],control_q=b["q"],
                            psnr_delta=round(v["psnr"]-b["psnr"],3),rate_ratio=round(v["bytes"]/b["bytes"],3),
                            encode_ratio=round(v["encode_ms"]/b["encode_ms"],3),
                            decode_ratio=round(v["decode_ms"]/b["decode_ms"],3)))
            item[codec]=counts
        result[name]=item
    return result


def make_viewer(sources,rows,out):
    viz = out/"visuals"
    viz.mkdir(exist_ok=True)
    records = []
    preferred = ("googlewiki.png","flower.jpg","coast.jpg","skimage-astronaut","synthetic-gradient-edge")
    selected = [s for k in preferred for s in sources if s[0]==k][:3]
    for index,(name,rgb,_,_) in enumerate(selected):
        source_file = f"{index}-source.png"
        Image.fromarray(rgb).save(viz/source_file,compress_level=2)
        rr = [r for r in rows if r["image"]==name]
        for q in (32,128):
            p = next((r for r in rr if r["codec"]=="PBC4" and r["q"]==q and r["variant"]=="scaled"),None)
            if p is None:
                continue
            comparisons = [p]
            for codec in ("JPEG","AVIF"):
                choices=[r for r in rr if r["codec"]==codec]
                if choices:
                    comparisons.append(min(choices,key=lambda r:abs(math.log(r["bytes"]/p["bytes"]))))
            versions=[dict(label="Source",file=source_file)]
            for r in comparisons:
                stream=generate(rgb,r["codec"],r["q"],r["variant"])
                recon=(decode if r["codec"]=="PBC4" else conventional_decode)(stream)
                if hashlib.sha256(recon.tobytes()).hexdigest()!=r["decoded_sha256"]:
                    raise RuntimeError("visual artifact did not reproduce measurement")
                file=f"{index}-{q}-{r['codec']}.png"
                Image.fromarray(recon).save(viz/file,compress_level=2)
                score=structural_similarity(rgb,recon,channel_axis=2,data_range=255)
                versions.append(dict(label=f"{r['codec']} q/step {r['q']} | {r['bpp']:.4f} bpp | "
                    f"{r['psnr']:.2f} dB | RGB SSIM {score:.4f} | {r['decode_ms']:.1f} ms",
                    file=file,ssim=float(score),bytes=r["bytes"]))
            records.append(dict(name=f"{name} — PBC step {q}",width=rgb.shape[1],height=rgb.shape[0],versions=versions))
    (viz/"manifest.json").write_text(json.dumps(records,indent=2))
    template=Path(__file__).with_name("viewer.html").read_text()
    (viz/"index.html").write_text(template.replace("/*DATA*/[]",json.dumps(records).replace("</","<\\/")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--images",type=Path,default=Path("hpt_data"))
    parser.add_argument("--out",type=Path,default=Path("pbc4-pass1-results"))
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--no-viewer",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    sources=fixtures(args.images)
    manifest=[dict(image=n,width=x.shape[1],height=x.shape[0],file_sha256=sha,source=kind,
                   rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest()) for n,x,sha,kind in sources]
    metadata=dict(platform=platform.platform(),cpu=platform.processor(),numpy=np.__version__,numba=numba.__version__,
                  pillow=pillow_version,avif=features.check("avif"),libjpeg=features.version("jpg"),
                  avif_version=features.version("avif"),repeats=args.repeats,images=manifest)
    if Path("/proc/cpuinfo").exists():
        metadata["cpu"]=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),metadata["cpu"])
    print("METADATA",json.dumps(metadata),flush=True)
    (args.out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    dummy=np.random.default_rng(42).integers(0,256,(64,65,3),dtype=np.uint8)
    decode(encode(dummy,8))
    conventional_decode(conventional_encode(dummy,"JPEG",50))
    if metadata["avif"]:
        conventional_decode(conventional_encode(dummy,"AVIF",50))
    rows,failures=[],[]
    settings=[("PBC4",q,"scaled") for q in QS]+[("PBC4",q,"uniform") for q in (8,32,128)]
    settings += [("PBC4",128,"base"),("JPEG",1,"standard")]
    settings += [("JPEG",q,"standard") for q in JPEG_Q[1:]]
    if metadata["avif"]:
        settings += [("AVIF",q,"standard") for q in AVIF_Q]
    for name,rgb,_,kind in sources:
        for codec,q,variant in settings:
            try:
                r=dict(image=name,source=kind,pixels=rgb.shape[0]*rgb.shape[1],codec=codec,q=q,variant=variant)
                r.update(timed(rgb,codec,q,variant,args.repeats))
                rows.append(r)
                print("ROW",json.dumps({k:v for k,v in r.items() if not k.endswith("sha256")}),flush=True)
            except Exception as exc:
                failures.append(dict(image=name,codec=codec,q=q,variant=variant,error=repr(exc)))
                print("FAIL",failures[-1],flush=True)
        if rows:
            with (args.out/"results.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (args.out/"failures.json").write_text(json.dumps(failures,indent=2))
    summary=summarize(rows)
    print("SUMMARY",json.dumps(summary),flush=True)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
    if not args.no_viewer:
        make_viewer(sources,rows,args.out)
    if any(f["codec"]=="PBC4" for f in failures):
        raise SystemExit("PBC4 benchmark failures")


if __name__=="__main__":
    main()
