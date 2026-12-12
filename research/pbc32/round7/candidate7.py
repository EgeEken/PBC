import dataclasses, time
import numpy as np
from numba import njit
from PIL import Image
from candidate6 import GlobalFast, clipped_sse, rate, serialized, sample_entropy
from final4 import ZeroExact
from pbc3_types import BitWriter, PBC3Result
from grid_entropy import rank_order
from rd_quant import quant
import pbc3_ops as ops

@njit(cache=True)
def fit_grid(a, pal, lut, neg):
    h,w=a.shape;idx=np.empty((h,w),np.uint16);z=np.empty((h,w),np.int16);s=0
    for y in range(h):
        for x in range(w):
            v=int(a[y,x]);j=lut[v+neg];d=v-int(pal[j]);s+=d*d;idx[y,x]=j;z[y,x]=pal[j]
    return idx,z,s

def proxy_brush(c,x,y,w,h,t,v,cfg,lam,cells,bits,shortlist,penalty,cb):
    bits=tuple(sorted(set(bits+((4,5,6) if lam<24 else (4,5)))))
    if lam<24:cells=tuple(sorted(set(cells+(1,2))))
    r=t-v;best=None;bd=0;score=clipped_sse(t,v);cand=[]
    for cs in cells:
        small=ops.signed_resample_cells(r,cs);neg,pos=ops.palette_bounds(small);scale=h*w/small.size
        base=max(0,score-scale*float(np.sum(small.astype(np.int32)**2,dtype=np.int64)))
        a=np.clip(small,-neg,pos).astype(np.int32);mask=ops.mask_from_values(small,cfg.mask_size,neg,pos,cfg.positive_bias)
        for b in bits:
            pal=ops.palette_generator(mask,b,neg,pos,cfg.positive_bias);bc=len(pal).bit_length()-1
            lut=ops.quantize_signed(np.arange(-neg,pos+1,dtype=np.int16),pal);idx,z,s=fit_grid(a,pal,lut,neg)
            _,inv=rank_order(pal);n=idx.size;step=4 if n>=4096 and idx.shape[0]>=16 else 1
            proxy=base+scale*s+lam*(125+min(n*bc,sample_entropy(idx,inv,1<<bc,step)*1.12+min(1<<bc,n)*5+32))
            p=dict(channel=c,x=x,y=y,w=w,h=h,cell_size=cs,indices=idx,palette_mode=0,palette=None,bitcount=bc,mask=mask,neg=neg,pos=pos,max_bitcount=b)
            cand.append((proxy,p,z,pal))
    for _,p,z,pal in sorted(cand,key=lambda a:a[0])[:shortlist]:
        d=ops.signed_resample(z,h,w).astype(np.int32);s=clipped_sse(t,v+d)
        if s>=score:continue
        s+=lam*rate(p,cb)
        if s<score:score=s;best=p;bd=d
    if best is not None and penalty and best['indices'].size>=64:
        pal=ops.palette_generator(best['mask'],best['max_bitcount'],best['neg'],best['pos'],cfg.positive_bias);order,inv=rank_order(pal)
        a=ops.signed_resample_cells(r,best['cell_size']);n=np.ascontiguousarray(inv[best['indices']]);z=quant(a,pal[order],n,lam*penalty/max(1,best['cell_size']**2),0)
        p=dict(best,indices=order[z].astype(np.uint16));dd=ops.signed_resample(pal[p['indices']],h,w).astype(np.int32)
        if clipped_sse(t,v+dd)+lam*rate(p,cb)<score:best,bd=p,dd
    return best,bd

class FastProxy(GlobalFast):
    @classmethod
    def prepare(cls,image,config=None,**kwargs):
        if config is None or config.warmup_ratio>0:return super().prepare(image,config,**kwargs)
        src=cls._to_image(image);alpha=cls._has_alpha(src)
        if alpha or src.mode!='RGB' or config.color_space not in ('RGB','YCbCr'):return super().prepare(image,config,**kwargs)
        ow,oh=src.size;r=cls._auto_downsample_rate(src.size,config.downsample_rate,config.auto_downsample_max_pixels)
        w,h=max(1,int(round(ow/r))),max(1,int(round(oh/r)))
        small=src if (w,h)==(ow,oh) else src.resize((w,h),Image.Resampling.BICUBIC,reducing_gap=2.0)
        if config.color_space!='RGB':small=small.convert(config.color_space)
        t=np.asarray(small,dtype=np.int32)
        return dict(target=t,w=w,h=h,channels=3,original_w=ow,original_h=oh,downsampled=(w,h)!=(ow,oh),has_alpha=False,orig_compare=src,warm_target=None)
    @classmethod
    def compress(cls,image,config=None,**kwargs):
        start=time.perf_counter();i=(.4,.6,.8,.95).index(config.learned_filler_q);cap,lam=cls.SCHEDULE[i];penalty=cls.PENALTIES[i]
        cfg=dataclasses.replace(config,auto_downsample_max_pixels=cap,use_lzma=False);prep=cls.prepare(image,cfg);t=prep['target'];h,w,ch=t.shape
        if prep['warm_target'] is not None:raise ValueError('warmup unsupported')
        bases=[int(round(float(t[:,:,c].mean()))) for c in range(ch)];cb=max(1,(ch-1).bit_length());ds=prep['downsampled'];ow,oh=prep['original_w'],prep['original_h'];alpha=prep['has_alpha'];ps=[]
        cv=np.broadcast_to(np.array(bases,np.int32),(h,w,ch)).copy()
        for c in range(ch):
            l=lam/(1.,1.10,.83,1.)[c];p,d=proxy_brush(c,0,0,w,h,t[:,:,c],cv[:,:,c],cfg,l,(4,8,16),(3,4,5),2,penalty,cb)
            if p is not None:ps.append(p);cv[:,:,c]+=d
        for c in range(ch):
            l=lam/(1.,1.10,.83,1.)[c]
            for y in range(0,h,2048):
                for x in range(0,w,2048):
                    ph,pw=min(2048,h-y),min(2048,w-x);tt=t[y:y+ph,x:x+pw,c];v=cv[y:y+ph,x:x+pw,c]
                    if clipped_sse(tt,v)<=l*110:continue
                    p,d=proxy_brush(c,x,y,pw,ph,tt,v,cfg,l,(1,2,4,8),(2,3),1,penalty,cb)
                    if p is not None:ps.append(p);v+=d
        bw=BitWriter();cls._write_header(bw,w,h,ow,oh,ds,cls.COLOR_SPACES[cfg.color_space],ch,cb,cfg.positive_bias,alpha,len(ps),bases)
        for p in ps:
            v=serialized(p,cb)
            if v[2]:cls._write_grid(bw,np.frombuffer(v[2],np.uint8),8)
            if v[4]:bw.write(v[3],v[4])
        data=cls.MAGIC+bytes([16,0])+bw.finish();out=cls._output_resize(cls._canvas_to_image(cv,cfg.color_space,alpha),(ow,oh))
        err=ops.final_mse(prep['orig_compare'],out) if cfg.compute_final_mse else None
        return PBC3Result(out,data,cfg,err,time.perf_counter()-start,len(data)*8,ow,oh,w,h,channels=ch)

class FastProxyQuant(FastProxy):
    PENALTIES=(.7,)*4

class FastProxyHigh(FastProxyQuant):
    SCHEDULE=((180000,240),(300000,120),(400000,70),(500000,48))
