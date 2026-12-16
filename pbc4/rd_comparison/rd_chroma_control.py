"""4:4:4 native JPEG/AVIF controls on the text image to avoid a chroma ceiling."""
import argparse,csv,hashlib,io,json,math,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,AvifImagePlugin
from skimage.metrics import structural_similarity
from rd_sweep import JPEG_Q,AVIF_Q,mse,normalized,decode_point
def main(root,images):
    image="googlewiki.png";src=ImageOps.exif_transpose(Image.open(images/image)).convert("RGB")
    rgb=np.asarray(src);ref=normalized(src);AvifImagePlugin.DEFAULT_MAX_THREADS=1
    rows=json.loads((root/"rows.json").read_text())
    rows=[r for r in rows if r["params"].get("subsampling")!="4:4:4"]
    for codec,qs in (("JPEG",JPEG_Q),("AVIF",AVIF_Q)):
        for q in qs:
            buf=io.BytesIO();start=time.perf_counter()
            if codec=="JPEG":
                src.save(buf,format="JPEG",quality=q,optimize=True,subsampling=0)
            else:
                src.save(buf,format="AVIF",quality=q,speed=8,subsampling="4:4:4",max_threads=1)
            enc=(time.perf_counter()-start)*1000;stream=buf.getvalue()
            start=time.perf_counter();rec=decode_point(stream,codec);dec=(time.perf_counter()-start)*1000
            arr=np.asarray(rec);err=mse(rgb,arr)
            ss=float(structural_similarity(ref,normalized(rec),channel_axis=2,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
            path=f"googlewiki/{codec.lower()}444-q{q}.bin";(root/path).write_bytes(stream)
            params=dict(q=q,subsampling="4:4:4")
            if codec=="AVIF":params["libavif"]="1.4.2"
            rows.append(dict(image=image,codec=codec,setting=f"q{q} (4:4:4)",canonical=False,
                params=params,bytes=len(stream),bpp=8*len(stream)/(src.width*src.height),psnr=10*math.log10(65025/err) if err else None,
                mse=err,ssim1024=ss,encode_ms=enc,decode_ms=dec,width=src.width,height=src.height,
                sha256=hashlib.sha256(stream).hexdigest(),rgb_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),stream=path))
        print(codec,"4:4:4",len(qs),"complete",flush=True)
    (root/"rows.json").write_text(json.dumps(rows,indent=2))
    with (root/"results.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader()
        w.writerows([{**r,"params":json.dumps(r["params"],sort_keys=True)} for r in rows])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--images",type=Path,required=True)
    a=p.parse_args();main(a.run,a.images)
