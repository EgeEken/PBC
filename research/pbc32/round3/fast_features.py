import numpy as np
from numba import njit
import learned_filler as lf
import pbc3_features as pf
import experiments as exp
from fast_search import Fast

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

class Fused(Fast):
    @classmethod
    def compress_stream(cls,image,config=None,**kwargs):
        old=lf.extract_features;lf.extract_features=features
        try:yield from super().compress_stream(image,config,**kwargs)
        finally:lf.extract_features=old

for name,cap,depth,fraction,shift,kind in [
 ('fused250',250000,200,1.,0.,'C'),('fused500',500000,200,1.,0.,'C'),('fused500fit',500000,128,.65,-.05,'CB'),('fused650',650000,200,.8,-.05,'C'),('fused650fit',650000,200,.8,-.05,'CB'),('fused1000',1000000,200,1.,0.,'C')]:
    exp.CLASSES[name]=type(name,(Fused,),dict(CAP=cap,DEPTH=depth,FRACTION=fraction,QSHIFT=shift,KIND=kind))

if __name__=='__main__':
    rng=np.random.default_rng(42);maxerr=0
    for i in range(100):
        h,w=rng.integers(1,160,2);t=rng.integers(0,256,(h,w,3),dtype=np.int32);cv=rng.integers(-100,400,(h,w,3),dtype=np.int32);args=(t,cv,(0,0,0,w,h),3,.6,w,h,50,3)
        a=pf.extract_features(*args);b=features(*args);maxerr=max(maxerr,float(np.max(np.abs(a-b))));np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6)
    print('100 feature-vector checks passed; maximum absolute difference:',maxerr)
