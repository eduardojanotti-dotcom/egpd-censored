"""Diagnostic: direct maximisation of the censored likelihood of the Bernstein model (m=10), without (ML) and with the N(0,1)
prior on xi (PML), on datasets of the main study. Separates the effect of the algorithm from that of the prior.
usage: bern_ml.py OUT REPS WORKERS n..."""
import os; os.environ.setdefault("OMP_NUM_THREADS","1")
import sys,zlib,warnings;import numpy as np,pandas as pd,run_nongpd as R,bayes_bern as Y
from numba import njit;from itertools import product;from multiprocessing import Pool;from scipy.stats import genpareto;from scipy.optimize import minimize
P=np.array([.95,.99,.999]);M=10;C=Y.binoms(M)
@njit(cache=True)
def em(B,it):
    n,m=B.shape;w=np.full(m,1/m);u=np.empty(m)
    for _ in range(it):
        u[:]=0
        for i in range(n):
            q=0.
            for k in range(m):q+=w[k]*B[i,k]
            if q>0:
                for k in range(m):u[k]+=B[i,k]/q
        w*=u/n;w/=w.sum()
    return w
def fitml(t,d,psd):
    B=np.empty((len(t),M));l0=np.log(t.sum()/d.sum())
    def th(v,w):
        a=Y.basis(v[0],v[1],t,d,C,B);return -np.inf if not np.isfinite(a) else a+Y.loglik(B,w)-.5*(v[1]/psd)**2
    def f(v):
        e=np.r_[v[2:],0.];e-=e.max();w=np.exp(e);w/=w.sum();L=th(v,w)
        if not np.isfinite(L):return 1e10,np.zeros(M+1)
        s=(B*w).sum(1);gw=(B/s[:,None]).sum(0)*w-len(t)*w;h=1e-5;g=np.empty(M+1);g[2:]=gw[:-1]
        for j in(0,1):
            a,b=v.copy(),v.copy();a[j]+=h;b[j]-=h;g[j]=(th(a,w)-th(b,w))/(2*h)
        g[~np.isfinite(g)]=0;return -L,-g
    opt=lambda v:minimize(f,v,jac=True,method="L-BFGS-B",bounds=[(l0-8,l0+8),(-.9,8)]+[(-15,15)]*(M-1),options=dict(maxiter=1500,maxfun=4000,ftol=1e-11))
    C_=[]
    lw=lambda w:np.clip(np.log(np.maximum(w,1e-5)[:-1]/max(w[-1],1e-5)),-14,14)
    for o in(-5,-4,-3.2,-2.6,-2.1,-1.7,-1.3,-1,-.7,-.4,0,.6):         # search along the ridge of (sigma, xi): best xi for each sigma
        z=None
        for x0 in(-.4,0,.3,.6,.9,1.2,1.6,2.1,2.8,3.8):
            if np.isfinite(Y.basis(l0+o,x0,t,d,C,B)):
                w=em(B,60);L=th(np.r_[l0+o,x0],w)
                if z is None or L>z[0]:z=(L,x0,w)
        if z:C_.append(opt(np.r_[l0+o,z[1],lw(z[2])]))
    C_.sort(key=lambda r:r.fun);best=C_[0]
    for r in C_[:3]:                                    # weights stuck at zero: solve the concave problem in w given theta, restart
        for _ in range(4):
            Y.basis(r.x[0],r.x[1],t,d,C,B);q=opt(np.r_[r.x[:2],lw(em(B,1500))])
            g=r.fun-q.fun
            if g>0:r=q
            if g<1e-3:break
        if r.fun<best.fun:best=r
    e=np.r_[best.x[2:],0.];w=np.exp(e-e.max());return np.r_[best.x[:2],w/w.sum()],-best.fun
def one(j):
    warnings.filterwarnings("ignore");rep,h,xi,n,cens,k,s=j
    g=np.random.default_rng([rep,n,int(100*xi),int(100*cens),zlib.crc32((h+k).encode())])
    x=genpareto.ppf(R.h_inv(h,g.uniform(size=n)),xi);c=g.uniform(0,s,n) if k=="unif" else g.exponential(s,n);t,d=np.minimum(x,c),x<=c
    o=[rep,h,xi,n,cens,k];q0=np.log(genpareto.ppf(R.h_inv(h,P),xi))
    for psd in(1e6,1.):
        v,L=fitml(t,d,psd);q=Y.quant(v[None],C,P)[0]-q0;o+=[v[1],*q,v[-1]*M,L]
    return o
if __name__=="__main__":
    o,reps,w=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);J=[(r,h,x,n,c,k,R.sigma_c(h,x,c,k)) for h,x,n,c,k in product(R.H,[.5,1.],[int(v) for v in sys.argv[4:]],[.25,.5],["unif","exp"]) for r in range(reps)]
    with Pool(w) as p:r=p.map(one,J,chunksize=2)
    pd.DataFrame(r,columns="rep H xi n cens ctype".split()+[a+b for a in("ml_","pml_") for b in("xi","r95","r99","r999","h1","L")]).to_csv(o,index=False)
