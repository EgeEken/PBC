import dataclasses, time
import numpy as np
from numba import njit
from final4 import ZeroExact
from pbc3_types import BitWriter, PBC3Result
import pbc3_ops as ops
from grid_entropy import rank_order
from rd_quant import quant

@njit(cache=True)
def clipped_sse(t,v):
    s=np.int64(0)
    for y in range(t.shape[0]):
        for x in range(t.shape[1]):
            d=np.int64(t[y,x])-max(0,min(255,np.int64(v[y,x])))
            s+=d*d
    return float(s)

@njit(cache=True)
def sample_entropy(idx,inv,k,step):
    h,w=idx.shape;freq=np.zeros((5,k),np.int64);count=0
    for y in range(0,h,step):
        for x in range(w):
            l=int(inv[idx[y,x-1]]) if x else 0;u=int(inv[idx[y-1,x]]) if y else 0;ul=int(inv[idx[y-1,x-1]]) if x and y else 0
            p=min(l,u) if ul>=max(l,u) else max(l,u) if ul<=min(l,u) else l+u-ul
            c=min(4,abs(l-u)+abs(l-ul)+abs(u-ul));s=(int(inv[idx[y,x]])-p)&(k-1);freq[c,s]+=1;count+=1
    cost=0.
    for c in range(5):
        total=freq[c].sum()
        for s in range(k):
            n=freq[c,s]
            if n:cost+=n*np.log2(total/n)
    return cost*(h*w/count)

def palette(p,bias):
    return ops.palette_generator(p['mask'],p['max_bitcount'],p['neg'],p['pos'],bias)

def quick_rate(p,bias):
    _,inv=rank_order(palette(p,bias));idx=p['indices'];b=p['bitcount'];n=idx.size
    step=4 if n>=4096 and idx.shape[0]>=16 else 1
    return 125+min(n*b,sample_entropy(idx,inv,1<<b,step)*1.12+min(1<<b,n)*5+32)

def serialized(p,cb):
    v=p.get('_serial_cache');idx=p['indices']
    if v is None or v[0] is not idx or v[1]!=cb:
        bw=BitWriter();ZeroExact._write_patch(bw,p,cb);v=(idx,cb,bytes(bw.data),bw.acc,bw.nbits);p['_serial_cache']=v
    return v

def rate(p,cb):
    v=serialized(p,cb);return len(v[2])*8+v[4]

def brush(c,x,y,w,h,t,v,cfg,lam,cells,bits,shortlist,penalty,cb):
    bits=tuple(sorted(set(bits+((4,5,6) if lam<24 else (4,5)))))
    if lam<24:cells=tuple(sorted(set(cells+(1,2))))
    r=t-v;best=None;bd=0;score=clipped_sse(t,v);cand=[]
    for cs in cells:
        small=ops.signed_resample_cells(r,cs);neg,pos=ops.palette_bounds(small);mask=ops.mask_from_values(small,cfg.mask_size,neg,pos,cfg.positive_bias)
        base=clipped_sse(t,v+ops.signed_resample(small,h,w));scale=h*w/small.size;a=np.clip(small,-neg,pos).astype(np.int32)
        for b in bits:
            pal=ops.palette_generator(mask,b,neg,pos,cfg.positive_bias);bc=ops.resolve_palette_bitcount(mask,b,neg,pos,cfg.positive_bias)
            lut=ops.quantize_signed(np.arange(-neg,pos+1,dtype=np.int16),pal);idx=lut[a+neg];z=pal[idx]
            p=dict(channel=c,x=x,y=y,w=w,h=h,cell_size=cs,indices=idx,palette_mode=0,palette=None,bitcount=bc,mask=mask,neg=neg,pos=pos,max_bitcount=b)
            err=small.astype(np.int32)-z;proxy=base+scale*np.sum(err*err,dtype=np.int64)+lam*quick_rate(p,cfg.positive_bias)
            cand.append((proxy,p,z))
    for _,p,z in sorted(cand,key=lambda a:a[0])[:shortlist]:
        d=ops.signed_resample(z,h,w).astype(np.int32);s=clipped_sse(t,v+d)
        if s>=score:continue
        s+=lam*rate(p,cb)
        if s<score:score=s;best=p;bd=d
    if best is not None and penalty and best['indices'].size>=64:
        pal=palette(best,cfg.positive_bias);order,inv=rank_order(pal);a=ops.signed_resample_cells(r,best['cell_size']);n=np.ascontiguousarray(inv[best['indices']]);z=quant(a,pal[order],n,lam*penalty/max(1,best['cell_size']**2),0)
        p=dict(best,indices=order[z].astype(np.uint16));dd=ops.signed_resample(pal[p['indices']],h,w).astype(np.int32)
        if clipped_sse(t,v+dd)+lam*rate(p,cb)<score:best,bd=p,dd
    return best,bd

class GlobalFast(ZeroExact):
    SCHEDULE=((125000,160),(200000,80),(250000,45),(320000,30))
    PENALTIES=(0.,0.,0.,0.)
    @classmethod
    def compress(cls,image,config=None,**kwargs):
        start=time.perf_counter();i=(.4,.6,.8,.95).index(config.learned_filler_q);cap,lam=cls.SCHEDULE[i];lam=(160,60,18,6)[i]*(lam/(160,60,18,6)[i]);penalty=cls.PENALTIES[i]
        cfg=dataclasses.replace(config,auto_downsample_max_pixels=cap,use_lzma=False);prep=cls.prepare(image,cfg);t=prep['target'];h,w,ch=t.shape
        if prep['warm_target'] is not None:raise ValueError('warmup unsupported')
        bases=[int(round(float(t[:,:,c].mean()))) for c in range(ch)];cb=max(1,(ch-1).bit_length());ds=prep['downsampled'];ow,oh=prep['original_w'],prep['original_h'];alpha=prep['has_alpha'];ps=[]
        cv=np.broadcast_to(np.array(bases,np.int32),(h,w,ch)).copy()
        for c in range(ch):
            l=lam/(1.,1.10,.83,1.)[c];p,d=brush(c,0,0,w,h,t[:,:,c],cv[:,:,c],cfg,l,(4,8,16),(3,4,5),2,penalty,cb)
            if p is not None:ps.append(p);cv[:,:,c]+=d
        for c in range(ch):
            l=lam/(1.,1.10,.83,1.)[c]
            for y in range(0,h,2048):
                for x in range(0,w,2048):
                    ph,pw=min(2048,h-y),min(2048,w-x);tt=t[y:y+ph,x:x+pw,c];v=cv[y:y+ph,x:x+pw,c]
                    if clipped_sse(tt,v)<=l*110:continue
                    p,d=brush(c,x,y,pw,ph,tt,v,cfg,l,(1,2,4,8),(2,3),1,penalty,cb)
                    if p is not None:ps.append(p);v+=d
        bw=BitWriter();cls._write_header(bw,w,h,ow,oh,ds,cls.COLOR_SPACES[cfg.color_space],ch,cb,cfg.positive_bias,alpha,len(ps),bases)
        for p in ps:
            v=serialized(p,cb)
            if v[2]:cls._write_grid(bw,np.frombuffer(v[2],np.uint8),8)
            if v[4]:bw.write(v[3],v[4])
        data=cls.MAGIC+bytes([16,0])+bw.finish();out=cls._output_resize(cls._canvas_to_image(cv,cfg.color_space,alpha),(ow,oh))
        err=ops.final_mse(prep['orig_compare'],out) if cfg.compute_final_mse else None
        return PBC3Result(out,data,cfg,err,time.perf_counter()-start,len(data)*8,ow,oh,w,h,channels=ch)

class GlobalAggressive(GlobalFast):
    SCHEDULE=((125000,160),(250000,110),(250000,38),(320000,26))
    PENALTIES=(.7,.7,.7,.7)
