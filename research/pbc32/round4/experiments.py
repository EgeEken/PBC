import math,time
from functools import lru_cache
import numpy as np
from numba import njit
from PIL import Image
import pbc3_ops as ops
import learned_filler as lf
from pbc3_types import BitReader, BitWriter, PBC3Config, PBC3Result
from pbc3_heads import DownsampleInitHead, FillerHead, SearchHead
from variants import VectorPBC3, spatial_order

@lru_cache(maxsize=32)
def synthesis_matrix(n,m):
    return np.asarray(Image.fromarray(np.eye(n,dtype=np.float32)).resize((m,n),ops.RESAMPLE_FILTER),dtype=np.float32).T.copy()

def fit_values(t,cv,patch,values,pal):
    h,w=t.shape;gh,gw=values.shape
    if (gh,gw)==(h,w):return patch,values
    ay=synthesis_matrix(gh,h);ax=synthesis_matrix(gw,w)
    bound=float(np.max(np.abs(ay).sum(0))*np.max(np.abs(ay).sum(1))*np.max(np.abs(ax).sum(0))*np.max(np.abs(ax).sum(1)))
    if bound<=0:return patch,values
    def loss(z):
        d=t-np.clip(cv+ops.signed_resample(z,h,w),0,255)
        return float(np.sum(d*d,dtype=np.float64))
    z=values.astype(np.float32);best=loss(z);best_idx=patch['indices'];best_values=values
    for _ in range(3):
        pred=cv+ay@z@ax.T;grad=ay.T@(t-np.clip(pred,0,255))@ax
        z=np.clip(z+grad/bound,float(pal.min()),float(pal.max()))
        idx=ops.quantize_signed(np.rint(z).astype(np.int16),pal);vals=pal[idx];score=loss(vals)
        if score<best:best=score;best_idx=idx;best_values=vals
    return dict(patch,indices=best_idx),best_values

@njit(cache=True)
def integral_fast(a):
    h,w=a.shape;out=np.zeros((h+1,w+1),np.int64)
    for y in range(h):
        s=0
        for x in range(w):
            s+=a[y,x];out[y+1,x+1]=out[y,x+1]+s
    return out

class ErrorCache:
    def __init__(self,target,canvas,bs):
        self.target=target;self.canvas=canvas;self.bs=bs
        self.err=[np.abs(target[:,:,c]-np.clip(canvas[:,:,c],0,255)).astype(np.int64) for c in range(target.shape[2])]
        self.stats=[ops._anchor_block_scores_kernel(np.ascontiguousarray(e,dtype=np.float64),bs) for e in self.err]
        self.sums=[float(e.sum()) for e in self.err];self.tables=[None]*len(self.err)
    def update(self,p):
        c,x,y,w,h=(p[k] for k in ('channel','x','y','w','h'));e=self.err[c];bs=self.bs
        old=e[y:y+h,x:x+w];new=np.abs(self.target[y:y+h,x:x+w,c]-np.clip(self.canvas[y:y+h,x:x+w,c],0,255))
        self.sums[c]+=float(new.sum()-old.sum());old[:]=new
        y0=y//bs;y1=(y+h+bs-1)//bs;x0=x//bs;x1=(x+w+bs-1)//bs
        sub=e[y0*bs:y1*bs,x0*bs:x1*bs]
        s,_,_=ops._anchor_block_scores_kernel(np.ascontiguousarray(sub,dtype=np.float64),bs)
        nx=(e.shape[1]+bs-1)//bs;self.stats[c][0].reshape(-1,nx)[y0:y1,x0:x1]=s.reshape(y1-y0,x1-x0)
        self.tables[c]=None
    def propose(self,target,canvas,config,rng,channel,step):
        c=channel;h,w,_=target.shape;scores,ys,xs=self.stats[c]
        k=min(config.top_k,len(scores));ids=np.argpartition(scores,-k)[-k:];ids=ids[np.argsort(scores[ids])[::-1]]
        anchors=[(c,int(ys[i]),int(xs[i])) for i in ids]
        if self.tables[c] is None:self.tables[c]=integral_fast(self.err[c])
        ia=self.tables[c];specs=[];sums=[];areas=[]
        for i in range(max(1,int(config.search_depth))):
            _,x,y,bw,bh,_,_=ops.sample_box(rng,anchors[i%len(anchors)],w,h,config)
            s=ia[y+bh,x+bw]-ia[y,x+bw]-ia[y+bh,x]+ia[y,x]
            if s<=0:continue
            specs.append((c,x,y,bw,bh));sums.append(float(s));areas.append(float(bw*bh))
        if not specs:return []
        q=ops.interp(config.search_q_start,config.search_q_end,step,config.patch_count);pre=q*ops.norm(sums)-(1-q)*ops.norm(areas)
        keep=sorted(ops.select_top_indices(pre,config.proposal_depth),key=lambda i:pre[i],reverse=True)
        return [specs[i] for i in keep]

@njit(cache=True)
def predict_grid(a,bitcount,inverse=False):
    out=np.empty_like(a);mask=(1<<bitcount)-1;h,w=a.shape
    for y in range(h):
        for x in range(w):
            src=out if inverse else a
            l=np.int64(src[y,x-1]) if x else 0;u=np.int64(src[y-1,x]) if y else 0;ul=np.int64(src[y-1,x-1]) if x and y else 0
            p=min(l,u) if ul>=max(l,u) else max(l,u) if ul<=min(l,u) else l+u-ul
            out[y,x]=(np.int64(a[y,x])+p if inverse else np.int64(a[y,x])-p)&mask
    return out

def rate_proxy(p,cb):
    a=p['indices'];b=p['bitcount'];n=a.size
    def entropy(arr):
        h=np.bincount(arr.ravel().astype(np.int64));h=h[h>0];return float(np.sum(h*np.log2(n/h)))
    return ops.patch_header_bits(cb,len(p['mask']))+min(n*b,min(entropy(a),entropy(predict_grid(a,b)))+min(1<<b,n)*2)

def select_rerank(model,target,canvas,cfg,rng,cb,step,c,entropy):
    h,w,ch=target.shape;boxes=lf.propose_boxes(target,canvas,cfg,rng,c,step)[:max(1,model.candidates)]
    if not boxes:return None,None
    q=model.q_override if model.q_override>=0 else ops.interp(cfg.q_start,cfg.q_end,step,cfg.patch_count)
    feats=model._featurize(target,canvas,boxes,step,q,w,h,cfg.patch_count,ch).astype(np.float32)
    logits,v=model._forward((feats-model.feat_mean)/model.feat_std);lam=lf.lambda_for_q(q,model.lmin,model.lmax);best=None;score=-np.inf
    for j in v[:,0].argsort()[::-1][:max(1,model.top_k)]:
        for a in np.argsort(logits[j])[::-1][:3]:
            p,z,d,b=lf.build_action(target,canvas,boxes[j],cfg,cb,int(a))
            if d<=0:continue
            s=d-lam*(rate_proxy(p,cb) if entropy else b)
            if s>score:best=(p,z);score=s
    return best if best is not None else (None,None)

def geometry(p):return tuple(p[k] for k in ('x','y','w','h'))

def share_candidate(model,target,canvas,cfg,cb,step,patch,values,previous):
    if patch is None or previous is None:return patch,values
    h,w,ch=target.shape;x,y,bw,bh=geometry(previous)
    if x+bw>w or y+bh>h:return patch,values
    c=patch['channel'];box=(c,*geometry(patch));d,b=lf._score_patch(target,canvas,box,cb,patch,values)
    best=patch,values;score=d/max(1,b)
    q=model.q_override if model.q_override>=0 else ops.interp(cfg.q_start,cfg.q_end,step,cfg.patch_count)
    boxes=[(k,x,y,bw,bh) for k in range(min(ch,3)) if k!=previous['channel']]
    if not boxes:return best
    feats=model._featurize(target,canvas,boxes,step,q,w,h,cfg.patch_count,ch).astype(np.float32);logits,_=model._forward((feats-model.feat_mean)/model.feat_std)
    for box,a in zip(boxes,logits.argmax(1)):
        p,z,d2,b2=lf.build_action(target,canvas,box,cfg,cb,int(a));s=d2/max(1,b2-64)
        if d2>=0.5*d and s>score:best=p,z;score=s
    return best

class Experiment(VectorPBC3):
    KIND='base'
    @classmethod
    def _output_resize(cls,image,size):
        return image.resize(size,cls.RESAMPLE_FILTER,reducing_gap=cls.RESAMPLE_REDUCING_GAP)
    @classmethod
    def pack(cls,bw,patches,cb,use_lzma,channels,warmup_split,stages):
        kind=cls.KIND
        if kind=='A':patches=spatial_order(patches,channels,warmup_split)
        if kind=='G':
            bw.write(len(stages),2)
            for i,w,h in stages:bw.write(i,32);bw.write(w,16);bw.write(h,16)
        prev=None
        for p in patches:
            if kind in ('F','CF','CBF'):
                bw.write(p['channel'],cb);g=geometry(p);same=prev==g;bw.write(int(same),1)
                if not same:
                    for v in g:bw.write(v,16)
                prev=g;bw.write(len(p['mask']),10)
                for bit in p['mask']:bw.write(bit,1)
                bw.write(p['neg'],8);bw.write(p['pos'],8);bw.write(p['max_bitcount'],4);bw.write(p['cell_size'],16)
                cls._write_grid(bw,p['indices'].ravel(),p['bitcount'])
            elif kind=='E':cls._write_patch(bw,dict(p,indices=predict_grid(p['indices'],p['bitcount'])),cb)
            else:cls._write_patch(bw,p,cb)
        method,body=cls._entropy_pack(bw.finish(),use_lzma)
        return cls.MAGIC+bytes([cls.VERSION,method])+body
    @classmethod
    def _decode_to_canvas(cls,data,max_patches=None):
        if isinstance(data,str):
            with open(data,'rb') as f:data=f.read()
        if cls.KIND not in ('E','F','G','CF','CBF') or data[4]==0:return VectorPBC3._decode_to_canvas(data,max_patches)
        _,body=cls._open_body(data);br=BitReader(body)
        ds,ow,oh,w,h,color,ch,cb,bias,alpha,count,base,warm,ww,wh,ws=cls._read_header(br)
        cv=np.zeros((h,w,ch),np.int32);cv[:]=base;prev=None;stages={}
        if cls.KIND=='G':
            for _ in range(br.read(2)):
                i=br.read(32);stages[i]=(br.read(16),br.read(16))
        n=count if max_patches is None else min(max_patches,count)
        for i in range(n):
            if warm and i==ws:cv=cls._resize_canvas(cv,ww,wh)
            if i in stages:cv=cls._resize_canvas(cv,*stages[i])
            if cls.KIND=='G':c,x,y,pw,ph,cs,vals,_=cls._read_patch(br,cb,bias)
            else:
                c=br.read(cb)
                if cls.KIND in ('F','CF','CBF'):
                    if br.read(1):
                        if prev is None:raise ValueError('missing geometry')
                        x,y,pw,ph=prev
                    else:x,y,pw,ph=[br.read(16) for _ in range(4)]
                    prev=(x,y,pw,ph)
                else:
                    x,y,pw,ph=[br.read(16) for _ in range(4)]
                    if br.read(1)!=0:raise ValueError('invalid palette mode')
                mask=[br.read(1) for _ in range(br.read(10))];neg,pos,mb,cs=br.read(8),br.read(8),br.read(4),br.read(16)
                b=ops.resolve_palette_bitcount(mask,mb,neg,pos,bias);pal=ops.palette_generator(mask,mb,neg,pos,bias)
                gh,gw=ops.ceil_div(ph,cs),ops.ceil_div(pw,cs);idx=cls._read_grid(br,gh*gw,b).reshape(gh,gw)
                if cls.KIND=='E':idx=predict_grid(idx,b,True)
                vals=pal[idx]
            ops.apply_grid(cv[:,:,c],x,y,pw,ph,cs,vals)
        if n==count and n in stages:cv=cls._resize_canvas(cv,*stages[n])
        return cv,color,ds,ow,oh,cv.shape[1],cv.shape[0],alpha,ch,count
    @classmethod
    def compress_stream(cls, image, config: PBC3Config = None, *, reuse=None, frame_every: int = 25, **kwargs):
        if config is None:
            config = PBC3Config(**kwargs)
        elif kwargs:
            config = PBC3Config(**{**config.__dict__, **kwargs})
        t0 = time.perf_counter()
        debug_lines = []
        prep = reuse if reuse is not None else cls.prepare(image, config)
        arr, target = prep["arr"], prep["target"]
        h, w, channels = prep["h"], prep["w"], prep["channels"]
        original_w, original_h = prep["original_w"], prep["original_h"]
        downsampled, has_alpha = prep["downsampled"], prep["has_alpha"]
        orig_compare, color_id, rate = prep["orig_compare"], prep["color_id"], prep["rate"]
        warm_w, warm_h = prep.get("warm_w"), prep.get("warm_h")
        warmup_patches, warm_target = prep.get("warmup_patches"), prep.get("warm_target")
        warmup_on = warmup_patches is not None
        did_warmup = False
        warmup_split = None
        if w > 65535 or h > 65535 or original_w > 65535 or original_h > 65535:
            raise ValueError("this prototype stores dimensions as uint16")
        if config.mask_size < 1 or config.mask_size > 1023:
            raise ValueError("mask_size must be in 1..1023")
        if config.auto_downsample_max_pixels < 1:
            raise ValueError("auto_downsample_max_pixels must be >= 1")
        if not (1 <= config.downsample_palette_bitcount <= 9 and 1 <= config.patch_palette_bitcount <= 9):
            raise ValueError("palette bitcounts must be in 1..9")
        if str(config.channel_cycle).lower() not in {"sum", "mod"}:
            raise ValueError('channel_cycle must be "Sum" or "Mod"')
        channel_bits = max(1, math.ceil(math.log2(channels)))
        base_values = [int(round(float(np.mean(arr[:, :, c])))) for c in range(channels)]
        canvas = np.zeros((h, w, channels), dtype=np.int32)
        for c, base in enumerate(base_values):
            canvas[:, :, c] = base
        if frame_every:
            yield {"event": "frame", "step": 0, "total": int(config.patch_count), "image": cls._canvas_to_image(canvas, config.color_space, has_alpha)}
        patches = []
        init_head = DownsampleInitHead()
        for c in range(channels):
            patch, values, init_cell, init_bits = init_head.select(c, target, canvas, w, h, config, channel_bits)
            if config.debug_print:
                print(f"[auto-init] channel {c}: cell={init_cell}, bitcount={init_bits}")
            ops.apply_grid(canvas[:, :, c], 0, 0, w, h, init_cell, values)
            patches.append(patch)
            if config.debug_mode:
                debug_lines.append(ops.debug_line("INIT", stream_patch=len(patches), channel=c, x=0, y=0, w=w, h=h, cell_size=init_cell, bitcount=init_bits))
        if frame_every:
            yield {"event": "frame", "step": 0, "total": int(config.patch_count), "image": cls._canvas_to_image(canvas, config.color_space, has_alpha)}
        channel_scores = [cls._channel_sum_error(target, canvas, c) for c in range(channels)]
        quality_target = float(config.quality_target_mae)
        filler = FillerHead(config, channel_bits, (h, w, channels), patches, (original_w, original_h))
        search = SearchHead()
        rng = np.random.default_rng(config.random_seed)
        applied = 0
        stages = []
        cache = ErrorCache(target,canvas,config.anchor_block_size) if cls.KIND in ('C','CB','CF','CBF') else None
        if cls.KIND=='G' and warmup_on:raise ValueError('G replaces legacy warmup')
        if cls.KIND=='G':
            source_color=orig_compare.convert(config.color_space)
            source_alpha=orig_compare.getchannel('A') if has_alpha else None
        for step in range(1, max(0, int(config.patch_count)) + 1):
            if cls.KIND=='G' and step in (max(2,config.patch_count//3+1),max(3,2*config.patch_count//3+1)):
                cap=min(original_w*original_h,canvas.shape[0]*canvas.shape[1]*2)
                if cap>1.2*canvas.shape[0]*canvas.shape[1]:
                    scale=math.sqrt(original_w*original_h/cap)
                    next_w,next_h=max(1,round(original_w/scale)),max(1,round(original_h/scale))
                    next_target=np.asarray(source_color.resize((next_w,next_h),cls.RESAMPLE_FILTER),dtype=np.int32)
                    if has_alpha:next_target=np.dstack((next_target,np.asarray(source_alpha.resize((next_w,next_h),cls.RESAMPLE_FILTER),dtype=np.int32)))
                    next_canvas=cls._resize_canvas(canvas,next_w,next_h)
                    old_error=float(np.mean((target-np.clip(canvas,0,255))**2));new_error=float(np.mean((next_target-np.clip(next_canvas,0,255))**2))
                    if new_error>max(1.0,old_error*1.10):
                        stages.append((len(patches),next_w,next_h));canvas,target=next_canvas,next_target
                        channel_scores=[cls._channel_sum_error(target,canvas,c) for c in range(channels)]
            current_channel = cls._choose_channel(channel_scores, step, channels, config.channel_cycle)
            boxes = None if filler.learned is not None else search.propose(target, canvas, config, rng, step, current_channel)
            if cls.KIND in ('D','D_raw'):
                patch,values=select_rerank(filler.learned,target,canvas,config,rng,channel_bits,step,current_channel,cls.KIND=='D')
            elif cache is not None:
                old_propose=lf.propose_boxes;lf.propose_boxes=cache.propose
                try:patch,values=filler.select(target,canvas,config,rng,channel_bits,step,current_channel,boxes,len(patches),debug_lines)
                finally:lf.propose_boxes=old_propose
            else:
                patch, values = filler.select(target, canvas, config, rng, channel_bits, step, current_channel, boxes, len(patches), debug_lines)
            if cls.KIND in ('B','CB','CBF') and patch is not None:
                c,x,y,pw,ph=(patch[k] for k in ('channel','x','y','w','h'))
                pal=ops.palette_generator(patch['mask'],patch['max_bitcount'],patch['neg'],patch['pos'],config.positive_bias)
                patch,values=fit_values(target[y:y+ph,x:x+pw,c].astype(np.float32),canvas[y:y+ph,x:x+pw,c].astype(np.float32),patch,values,pal)
            if cls.KIND in ('F','CF','CBF') and len(patches)>channels:
                patch,values=share_candidate(filler.learned,target,canvas,config,channel_bits,step,patch,values,patches[-1])
            if patch is None:
                break
            c = patch["channel"]
            ops.apply_grid(canvas[:, :, c], patch["x"], patch["y"], patch["w"], patch["h"], patch["cell_size"], values)
            patches.append(patch)
            if cache is not None:
                cache.update(patch);channel_scores=cache.sums
            else:channel_scores[c] = cls._channel_sum_error(target, canvas, c)
            applied += 1
            if warmup_on and not did_warmup and applied == warmup_patches:
                canvas = cls._resize_canvas(canvas, warm_w, warm_h)
                target = warm_target
                channel_scores = [cls._channel_sum_error(target, canvas, c) for c in range(channels)]
                warmup_split = len(patches)
                did_warmup = True
                if cache is not None:cache=ErrorCache(target,canvas,config.anchor_block_size)
            if config.debug_mode:
                debug_lines.append(ops.debug_line("APPLIED", patch_step=step, stream_patch=len(patches), channel=c, channel_score=f"{channel_scores[c]:.4f}", x=patch["x"], y=patch["y"], w=patch["w"], h=patch["h"], cell_size=patch["cell_size"]))
            if config.debug_print:
                print("|", end="", flush=True)
            if frame_every and applied % frame_every == 0:
                yield {"event": "frame", "step": step, "total": int(config.patch_count), "image": cls._canvas_to_image(canvas, config.color_space, has_alpha)}
            if quality_target > 0 and float(np.mean(np.abs(target - np.clip(canvas, 0, 255)))) <= quality_target:
                break
        if config.debug_print:
            print()
        bw = BitWriter()
        cls._write_header(
            bw, w, h, original_w, original_h, downsampled, color_id, channels, channel_bits,
            config.positive_bias, has_alpha, len(patches), base_values,
            warmup=(warm_w, warm_h, warmup_split) if did_warmup else None,
        )
        data=cls.pack(bw,patches,channel_bits,config.use_lzma,channels,warmup_split,stages)
        out_img = cls._canvas_to_image(canvas, config.color_space, has_alpha)
        if out_img.size != (original_w, original_h):
            out_img = cls._output_resize(out_img,(original_w, original_h))
        mse = ops.final_mse(orig_compare, out_img) if config.compute_final_mse else None
        total_seconds = time.perf_counter() - t0
        debug_path = None
        if config.debug_mode:
            ts = time.strftime("%Y%m%d_%H%M%S")
            debug_path = config.debug_path or f"debug_{ts}.txt"
            with open(debug_path, "w", encoding="utf-8") as f:
                f.write(ops.debug_line("CONFIG", **{k: v for k, v in config.__dict__.items() if k not in {"debug_path"}}) + "\n")
                f.write(ops.debug_line("IMAGE", original_w=original_w, original_h=original_h, working_w=w, working_h=h, original_pixels=original_w * original_h, working_pixels=w * h, downsample_rate=f"{rate:.6f}", downsampled=int(downsampled), has_alpha=int(has_alpha)) + "\n")
                for line in debug_lines:
                    f.write(line + "\n")
        yield {
            "event": "done",
            "result": PBC3Result(
                out_img, data, config, mse, total_seconds, len(data) * 8,
                original_w, original_h, canvas.shape[1], canvas.shape[0], debug_path, channels=channels,
            ),
        }

CLASSES={'base':VectorPBC3}
for _k,_v in [('A',0),('B',0),('C',0),('D',0),('D_raw',0),('E',1),('F',2),('G',3)]:
    CLASSES[_k]=type('PBC32_'+_k,(Experiment,),{'KIND':_k,'VERSION':_v})

for _k,_v in [('CB',0),('CF',2),('CBF',2)]:
    CLASSES[_k]=type('PBC32_'+_k,(Experiment,),{'KIND':_k,'VERSION':_v})
