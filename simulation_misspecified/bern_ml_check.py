"""Check of bern_ml.py: is the maximum found from 6 starting points beaten by 20 random starting points (weights included)?"""
import re,inspect,numpy as np,bern_ml as B,run_nongpd as R,zlib,sys
from itertools import product;from multiprocessing import Pool
def ref(t,d):
    """random starting values for sigma, xi and the weights, then the same polishing: independent search for a better maximum"""
    src=inspect.getsource(B.fitml).replace("def fitml(","def fitr(");i=src.index("    for o in(-5");j=src.index("    C_.sort(")
    src=src[:i]+"""    g=np.random.default_rng(int(1e6*t.sum())%2**31)
    for _ in range(40):
        v=np.r_[l0+g.uniform(-5,1),g.uniform(-.5,3.5),g.normal(0,2,M-1)]
        if np.isfinite(Y.basis(v[0],v[1],t,d,C,B)):C_.append(opt(v))
"""+src[j:]
    exec(src,B.__dict__);return B.fitr(t,d,1e6)
def one(j):
    rep,h,xi,n,c,k=j;g=np.random.default_rng([rep,n,int(100*xi),int(100*c),zlib.crc32((h+k).encode())]);s=R.sigma_c(h,xi,c,k)
    x=B.genpareto.ppf(R.h_inv(h,g.uniform(size=n)),xi);z=g.uniform(0,s,n) if k=="unif" else g.exponential(s,n);t,d=np.minimum(x,z),x<=z
    a,La=B.fitml(t,d,1e6);b,Lb=ref(t,d);qa,qb=(B.Y.quant(v[None],B.C,B.P)[0][1] for v in(a,b));return Lb-La,qb-qa
if __name__=="__main__":
    J=[(r,h,x,500,c,k) for r in range(1) for h,x,c,k in product(R.H,[.5,1.],[.25,.5],["unif","exp"])]
    with Pool(4) as p:r=np.array(p.map(one,J))
    print(len(r),"samples; loglik gain with random starts: max",r[:,0].max().round(3),"share>0.1",(r[:,0]>.1).mean(),"share < -0.1",(r[:,0]<-.1).mean(),"| |log q99 change| median, 90%",np.quantile(abs(r[:,1]),[.5,.9]).round(3))
