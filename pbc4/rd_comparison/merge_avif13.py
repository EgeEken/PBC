"""Decode the 1.3.0 AVIF streams with the same 1.4.2 decoder used for other points."""
import argparse,csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,AvifImagePlugin
from skimage.metrics import structural_similarity
from rd_sweep import IMAGES,mse,normalized,decode_point
def main(root,images):
    rows=json.loads((root/"rows.json").read_text())
    rows=[r for r in rows if r["params"].get("libavif")!="1.3.0"]
    for r in rows:
        if r["codec"]=="AVIF" and "libavif" not in r["params"]:
            r["params"]["libavif"]="1.4.2";r["setting"]+=" (libavif 1.4.2)"
    AvifImagePlugin.DEFAULT_MAX_THREADS=1
    for name in IMAGES:
        src=ImageOps.exif_transpose(Image.open(images/name)).convert("RGB")
        rgb=np.asarray(src);ref=normalized(src)
        for r in json.loads((root/Path(name).stem/"avif13.json").read_text()):
            if r.pop("source_rgb_sha256")!=hashlib.sha256(rgb.tobytes()).hexdigest():raise ValueError("source hash mismatch")
            data=(root/r["stream"]).read_bytes()
            if hashlib.sha256(data).hexdigest()!=r["sha256"]:raise ValueError("stream hash mismatch")
            start=time.perf_counter();rec=decode_point(data,"AVIF");dec=(time.perf_counter()-start)*1000
            arr=np.asarray(rec);err=mse(rgb,arr)
            ss=float(structural_similarity(ref,normalized(rec),channel_axis=2,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
            r.update(mse=err,psnr=10*math.log10(65025/err) if err else None,ssim1024=ss,decode_ms=dec,rgb_sha256=hashlib.sha256(arr.tobytes()).hexdigest())
            rows.append(r)
        print(name,"1.3 points decoded",flush=True)
    (root/"rows.json").write_text(json.dumps(rows,indent=2))
    with (root/"results.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader()
        w.writerows([{**r,"params":json.dumps(r["params"],sort_keys=True)} for r in rows])
    meta=json.loads((root/"metadata.json").read_text())
    meta["additional_avif_encoder"]={"pillow":"11.3.0","libavif":"1.3.0","decode":"Pillow 12.3.0 / libavif 1.4.2"}
    (root/"metadata.json").write_text(json.dumps(meta,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--images",type=Path,required=True)
    a=p.parse_args();main(a.run,a.images)
