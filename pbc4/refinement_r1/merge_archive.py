"""Merge verified fresh research rows; this never reads or modifies SQLite."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps

def merge(old,rows,images):
    hashes={}
    for row in rows:
        if "error" in row:continue
        name=row["image"]
        if name not in old["images"]:
            path=images/name;raw=path.read_bytes()
            rgb=np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
            old["images"][name]=dict(name=name,role="new evaluation",width=rgb.shape[1],height=rgb.shape[0],
                file_sha256=hashlib.sha256(raw).hexdigest(),rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),rows=[])
        image=old["images"][name]
        if name not in hashes:hashes[name]=hashlib.sha256((images/name).read_bytes()).hexdigest()
        assert hashes[name]==image["file_sha256"]
        prior=[r for r in image["rows"] if (r["codec"],r["variant"])==(row["codec"],row["variant"])]
        if prior and any(r["stream_sha256"]!=row["stream_sha256"] or r["rgb_sha256"]!=row["rgb_sha256"] for r in prior):
            raise ValueError(f"Existing fixed policy changed: {name} {row['codec']} {row['variant']}")
        image["rows"]=[r for r in image["rows"] if (r["codec"],r["variant"])!=(row["codec"],row["variant"])]+[row]
    old["label"]="PBC4 · native refinement and adaptive initialization"
    old["note"]="Frozen research: earlier brush and geometry sweeps plus fresh serial refinement trials. The table and chart tooltips identify timing scopes. The selected layered candidate was re-encoded after a pixel-exact speed optimization; older research policies retain their measured timing scopes. Compare speeds within the fresh serial refinement scope, not across historical passes. New AVIF speed=6 points are actual encodes; quality matching is nearest observed, not extrapolated. Archived reconstructions are native PNGs regenerated on demand and validated against the original RGB hash. Run fresh if the installed codec build cannot reproduce a historical row."
    return old

if __name__=="__main__":
    root=Path("refine4/run");path=Path("hf_exp/pbc4_experimental/archive.json")
    rows=json.loads((root/"rows.json").read_text())
    for name in ("external.json","extended.json","refreshed.json"):
        if (root/name).exists():rows+=json.loads((root/name).read_text())
    old=json.loads(path.read_text())
    result=merge(old,rows,Path("data"))
    path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    print("Archive measurements:",sum(len(i["rows"]) for i in result["images"].values()))
