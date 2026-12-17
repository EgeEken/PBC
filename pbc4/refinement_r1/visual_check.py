from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from PBC3 import PBC3
from pbc4_experimental import registry

# Native pixels; no image resize except optional display by the host.
OUT=Path("refine4/run")
crops={
 "googlewiki.png":(12,193,352,413),
 "flower.jpg":(1720,850,2060,1070),
 "coast.jpg":(2260,840,2600,1060),
 "sunset.jpg":(1150,1720,1490,1940),
}
for name,box in crops.items():
 im=ImageOps.exif_transpose(Image.open(Path("data")/name)).convert("RGB")
 width,height=box[2]-box[0],box[3]-box[1]
 variants=("Original","PBC3","PBC4A","PBC4_LAYERED")
 sheet=Image.new("RGB",(width*len(variants),(height+26)*2),"#171b24");draw=ImageDraw.Draw(sheet)
 for iy,p in enumerate(("compression","high_quality")):
  for ix,c in enumerate(variants):
   if c=="Original":rec=im
   else:
    b=(OUT/Path(name).stem/f"{c}-{p}.bin").read_bytes()
    rec=PBC3.decompress(b).image.convert("RGB") if c=="PBC3" else Image.fromarray(registry.decode(b))
   sheet.paste(rec.crop(box),(ix*width,iy*(height+26)+26))
   draw.text((ix*width+5,iy*(height+26)+5),f"{c} / {p}",fill="white")
 sheet.save(OUT/(Path(name).stem+"-visual.png"))
