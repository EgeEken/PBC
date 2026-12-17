"""Export the frozen research rows, keeping prior timing provenance separate from new trials."""
import json
from pathlib import Path

MAPPING={
    "macro-fovea_full-budget":"PBC4A","shape-control":"PBC4A",
    "macro-fovea_full-0.45":"PBC4A_FIXED","macro-palette_full-0.45-learned":"PBC4A_PRIORITY",
    "macro-guided-0.45":"PBC4A_GUIDED","macro-palette_full-0.45":"PBC4A_RECT",
    "shape-straight":"PBC4_RIBBON","shape-curved":"PBC4_CURVE",
    "shape-stencil":"PBC4_STENCIL","shape-router":"PBC4_ROUTER","PBC3.1":"PBC3",
}
PRESETS=("compression","balanced","quality","high_quality")


def build(root):
    source=json.loads((root/"brush4/sources.json").read_text())
    out={x["name"]:{**x,"rows":[]} for x in source if x["role"]=="evaluation"}
    old=json.loads((root/"rd4/run/rows.json").read_text())
    prior=json.loads((root/"brush4/run/all_results.json").read_text())
    shapes=json.loads((root/"shape4/run/rows.json").read_text())
    timing=json.loads((root/"shape4/run/timing.json").read_text())
    anchors={r["image"]:r["bytes"] for r in old if r["codec"]=="PBC3.1" and r["setting"]=="compression"}
    anchors.update({r["image"]:r["bytes"] for r in prior if r["setting"]=="PBC3.1" and r["preset"]=="compression"})
    for origin,rows in (("RD pass 1",old),("Brush A",prior),("Brush geometry",shapes)):
        for r in rows:
            name=r["image"]
            if name not in out or r.get("status","ok")!="ok" or r.get("psnr") is None:continue
            if origin=="RD pass 1":
                codec={"PBC3.1":"PBC3","JPEG":"JPEG","AVIF":"AVIF"}.get(r["codec"])
                variant=r["setting"]
                if codec=="PBC3" and not r["canonical"]:continue
            else:
                codec=MAPPING.get(r["setting"]);variant=r["preset"]
                if variant=="extreme":continue
                if codec and codec.startswith("PBC4") and r["target_bytes"]<anchors[name]:continue
            if codec is None:continue
            # The frozen external-codec curves are preserved, including bracketing points.
            item=dict(image=name,codec=codec,variant=variant,bytes=r["bytes"],bpp=r["bpp"],
                      mse=r["mse"],psnr=r["psnr"],encode_seconds=r["encode_ms"]/1000,
                      decode_seconds=r["decode_ms"]/1000,ssim1024=r.get("ssim1024"),timing_scope=origin,
                      stream_sha256=r["sha256"],rgb_sha256=r["rgb_sha256"])
            if origin=="RD pass 1":item["params"]=r["params"]
            if codec.startswith("PBC4"):item["target_bytes"]=r["target_bytes"]
            for t in timing:
                role={"PBC4A":"current","PBC4_ROUTER":"router","AVIF":"avif"}.get(codec)
                if role and t["image"]==name and t["role"]==role and t["bytes"]==r["bytes"] and abs(t["psnr"]-r["psnr"])<1e-8:
                    item["decode_seconds"]=t["median_ms"]/1000
                    item["timing_scope"]=origin+" encode; warm serial decode"
                    break
            out[name]["rows"].append(item)
    return dict(label="PBC4-A / brush geometry · 2026-12-17",images=out,
                note="Frozen development measurements. Lower-than-compression PBC4 probes excluded. Historical encode/decode timings span different sweeps and parallel load; some decode points use a separate warm serial median. Do not rank speed across those timing scopes. Click a point to regenerate and hash-verify its original native RGB pixels; older codec builds may not reproduce. Run fresh for same-host timing.")


if __name__=="__main__":
    import sys
    root=Path(sys.argv[1])
    Path(__file__).with_name("archive.json").write_text(json.dumps(build(root),separators=(",",":"))+"\n")
