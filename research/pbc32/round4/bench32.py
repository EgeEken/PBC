import argparse,csv,math,random,statistics,time
from pathlib import Path
from PIL import Image
import numpy as np
from experiments import CLASSES
import extras
import fast_search
import palette_search
import fast_features
import grid_entropy
import grid_range
import grid_rans
import exact_search
import grid_hybrid
import native_bits
import rd_quant
import fast_output
import profile4
import centroid4
import final4
from pbc3_types import PBC3Config
from learned_filler import LearnedFiller
PRESETS=('compression','balanced','quality','high_quality')

def mse(src,dst):
    a=np.asarray(src.convert(dst.mode));b=np.asarray(dst);s=0
    for y in range(0,a.shape[0],128):
        d=a[y:y+128].astype(np.int32)-b[y:y+128].astype(np.int32);s+=int(np.sum(d*d,dtype=np.int64))
    return s/a.size

def main():
    p=argparse.ArgumentParser();p.add_argument('--images',default='../hpt_data');p.add_argument('--out',required=True);p.add_argument('--repeats',type=int,default=1);p.add_argument('--decode-repeats',type=int,default=2);p.add_argument('--files',nargs='*');p.add_argument('--variants',nargs='+',default=['base','A','B','C','D','D_raw','E','F','G']);p.add_argument('--presets',nargs='+',default=PRESETS);args=p.parse_args()
    model=str(Path('patch_policy.npz').resolve());assert type(LearnedFiller.load(model)).__name__=='LearnedFiller'
    rng=random.Random(2003)
    warm=Image.fromarray(np.random.default_rng(42).integers(0,256,(128,128,3),dtype=np.uint8));cfg=PBC3Config.balanced(learned_filler_model_path=model,compute_final_mse=False,patch_count=2)
    for k in args.variants:
        r=CLASSES[k].compress(warm,cfg);d=CLASSES[k].decompress(r.data);assert np.array_equal(np.asarray(r.image),np.asarray(d.image)),k
    paths=sorted(Path(args.images).glob('*')) if not args.files else [Path(args.images)/n for n in args.files]
    with open(args.out,'w',newline='') as f:
        writer=None
        for path in paths:
            with Image.open(path) as src:
                src.load()
                for preset in args.presets:
                    cfg=getattr(PBC3Config,preset)(learned_filler_model_path=model,compute_final_mse=False)
                    data={};recon={};et={k:[] for k in args.variants};dt={k:[] for k in args.variants};meta={}
                    for _ in range(args.repeats):
                        order=list(args.variants);rng.shuffle(order)
                        for k in order:
                            t=time.perf_counter();r=CLASSES[k].compress(src,cfg);et[k].append((time.perf_counter()-t)*1000)
                            if k in data:assert r.data==data[k],(k,path,preset,'nondeterministic')
                            else:data[k]=r.data;recon[k]=r.image;meta[k]=(r.working_width,r.working_height)
                    for _ in range(args.decode_repeats):
                        order=list(args.variants);rng.shuffle(order)
                        for k in order:
                            t=time.perf_counter();d=CLASSES[k].decompress(data[k]);dt[k].append((time.perf_counter()-t)*1000)
                            assert np.array_equal(np.asarray(d.image),np.asarray(recon[k])),(k,path,preset,'decode')
                    base=recon.get('base');base_data=data.get('base')
                    for k in args.variants:
                        if k in ('A','C','E','C2','E2','exact','rangeexact','ransexact','hybridexact','nativeexact','nativerange','nativerans','nativehybrid') and base is not None:assert np.array_equal(np.asarray(recon[k]),np.asarray(base)),(k,path,preset,'baseline pixels')
                        if k in ('C','C2','exact','nativeexact') and base_data is not None:assert data[k]==base_data,(k,path,preset,'baseline bytes')
                        err=mse(src,recon[k]);n=src.width*src.height
                        row=dict(image=path.name,preset=preset,variant=k,pixels=n,working_pixels=meta[k][0]*meta[k][1],bytes=len(data[k]),bpp=len(data[k])*8/n,mse=err,psnr=10*math.log10(65025/err) if err else float('inf'),encode_ms=statistics.median(et[k]),decode_ms=statistics.median(dt[k]),encode_trials=';'.join(map(str,et[k])),decode_trials=';'.join(map(str,dt[k])),identical_bytes=data[k]==base_data,identical_pixels=base is not None and np.array_equal(np.asarray(recon[k]),np.asarray(base)))
                        if writer is None:writer=csv.DictWriter(f,fieldnames=row.keys());writer.writeheader()
                        writer.writerow(row)
                    f.flush();print(path.name,preset,' '.join(f'{k}:{len(data[k])}/{statistics.median(et[k]):.0f}ms' for k in args.variants),flush=True)
if __name__=='__main__':main()
