import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from pbc4_experimental import registry,refine
from pilot import metric
rows=[]
for r in json.load(open("refine4/global_training.json")):
    if r["image"] not in ("15k_kills.png","ratedistortion.png","stockpoint.jpg","mario64.png"):continue
    rgb=np.array(ImageOps.exif_transpose(Image.open(Path("data")/r["image"])).convert("RGB"))
    n=r["bytes"];f=registry.decide(rgb,n)
    row={"image":r["image"],"preset":r["preset"],"project3":r["project3"],"ink":r["ink"]}
    for v in ("layered","layered35"):
        s=refine.encode(rgb,n,v,f);row[v]=metric(rgb,refine.decode(s))[0]
    rows.append(row);print(row,flush=True)
Path("refine4/layered_training.json").write_text(json.dumps(rows,indent=2))
