import numpy as np
from numba import njit
import pbc3_ops as ops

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
def _stats(t,cv):
    h,w=t.shape;n=h*w
    sm=ss=sa=ts=tss=cs=css=be=bae=dx=dy=lx=ly=0.
    mi=2147483647;ma=-2147483648;pos=neg=zero=0
    for y in range(h):
        for x in range(w):
            a=int(t[y,x]);b=int(cv[y,x]);r=a-b
            sm+=r;ss+=float(r)*r;sa+=abs(r);ts+=a;tss+=float(a)*a;cs+=b;css+=float(b)*b
            d=a-min(255,max(0,b));be+=float(d)*d;bae+=abs(d)
            mi=min(mi,r);ma=max(ma,r);pos+=r>0;neg+=r<0;zero+=abs(r)<2
            if x+1<w:dx+=abs(int(t[y,x+1])-int(cv[y,x+1])-r)
            if y+1<h:dy+=abs(int(t[y+1,x])-int(cv[y+1,x])-r)
            if x+2<w:lx+=abs(int(t[y,x+2])-int(cv[y,x+2])-2*(int(t[y,x+1])-int(cv[y,x+1]))+r)
            if y+2<h:ly+=abs(int(t[y+2,x])-int(cv[y+2,x])-2*(int(t[y+1,x])-int(cv[y+1,x]))+r)
    hist=np.zeros(ma-mi+1,np.int64)
    for y in range(h):
        for x in range(w):hist[int(t[y,x])-int(cv[y,x])-mi]+=1
    cumulative=np.cumsum(hist);quantiles=np.empty(5,np.float64)
    for i,p in enumerate((.05,.25,.5,.75,.95)):
        rank=(n-1)*p;lo=int(rank);hi=min(n-1,lo+1)
        a=np.searchsorted(cumulative,lo+1)+mi;b=np.searchsorted(cumulative,hi+1)+mi
        quantiles[i]=a+(b-a)*(rank-lo)
    unique=0;last=2147483647
    for i in range(len(hist)):
        if hist[i]:
            v=int(np.rint((i+mi)/2.0))
            if v!=last:unique+=1;last=v
    dx=dx/(h*(w-1)) if w>1 else 0.;dy=dy/((h-1)*w) if h>1 else 0.
    lx=lx/(h*(w-2)) if w>2 else 0.;ly=ly/((h-2)*w) if h>2 else 0.
    return np.array([sm/n,np.sqrt(max(0.,ss/n-(sm/n)**2)),sa/n,np.sqrt(ss/n),mi,ma,quantiles[0],quantiles[1],quantiles[2],quantiles[3],quantiles[4],pos/n,neg/n,zero/n,unique/n,dx,dy,dx+dy,lx+ly,ts/n,np.sqrt(max(0.,tss/n-(ts/n)**2)),cs/n,np.sqrt(max(0.,css/n-(cs/n)**2)),be/n,bae/n],np.float32)

def features(target,canvas,box,step,q,image_w,image_h,patch_count,n_channels):
    c,x,y,w,h=box
    head=np.array([w/image_w,h/image_h,w*h/(image_w*image_h),np.log((w+1e-6)/(h+1e-6)),c/max(1,n_channels-1),step/max(1,patch_count),q],np.float32)
    return np.concatenate((head,_stats(target[y:y+h,x:x+w,c],canvas[y:y+h,x:x+w,c])))

