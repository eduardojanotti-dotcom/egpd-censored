"""Extreme quantiles from the saved fits: rebuild each dataset from its seed, refit H once at the
saved theta, invert the fitted distribution. Saved survival values are reproduced as a check (col chk).
usage: quantiles.py RESULTS OUT [first_rep last_rep workers]"""
import sys, zlib, warnings, functools
from multiprocessing import Pool
import numpy as np, pandas as pd, run_nongpd as R, fastfit as F
from scipy.stats import genpareto
from scipy.special import betainc
P = np.array([.95, .99, .999]); KEY = ["rep","H","xi","n","cens","ctype"]
@functools.lru_cache(None)
def sc(h, xi, c, k): return R.sigma_c(h, xi, c, k)
@functools.lru_cache(None)
def tq(h, xi): return genpareto.ppf(R.h_inv(h, P), xi), genpareto.ppf(R.h_inv(h, 1-np.array(R.SURV)), xi)
def inv_sf(sf, s):
    """v=1-u with sf(v)=s, by bisection on log v (sf increasing in v)"""
    lo, hi = np.full(len(s), -70.), np.zeros(len(s))
    for _ in range(50):
        mid = (lo+hi)/2; up = sf(np.exp(mid)) < s; lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    return np.exp(hi)
def one(g):
    warnings.filterwarnings("ignore")
    (rep, h, xi, n, cens, k), rows = g; s = sc(h, xi, cens, k)
    rng = np.random.default_rng([rep, n, int(100*xi), int(100*cens), zlib.crc32((h+k).encode())])
    x = genpareto.ppf(R.h_inv(h, rng.uniform(size=n)), xi)
    c = rng.uniform(0, s, n) if k == "unif" else rng.exponential(s, n)
    t, d = np.minimum(x, c), x <= c; q, qs = tq(h, xi); out = []
    for model, m, xh, sh, S10, S05, S01, conv in rows:
        if not np.isfinite(xh): out.append((rep,h,xi,n,cens,k,model,m,conv,*[np.nan]*4)); continue
        G = lambda y: genpareto.sf(y, xh, scale=sh); s_ = 1-P
        if model == "gpd0": sf = lambda v: v
        elif model in ("Beta", "BetaML"):
            if model == "BetaML":
                v5, S5 = (G(qs[1]), S05) if S05 > 1e-9 else (G(qs[0]), S10)
                kap = np.log1p(-S5)/np.log1p(-v5) if 1e-9 < S5 < 1 and v5 > 0 else \
                    R.beta_ml(t, d, [[0, np.log(sh), xh], [1, np.log(sh/2), .5]])[0]
            else:
                Z = genpareto.cdf(t, xh, scale=sh); K = R.Beta_one_parameter()
                K.fit(R.CensoredData(uncensored=Z[d], right=Z[~d])); kap = K.a
            sf = lambda v: -np.expm1(kap*np.log1p(-np.minimum(v, 1-1e-16)))
        else:
            Z = genpareto.cdf(t, xh, scale=sh); K = R.KERNEL[model]()
            K.fit(R.CensoredData(uncensored=Z[d], right=Z[~d]), m=m)
            if model == "Histogram":
                a, w = K.ω[-1]/K.widths[-1], K.widths[-1]
                sf = lambda v: np.where(v <= w, a*v, 1-K.cdf(1-np.asarray(v)))
            else:
                j = np.arange(1, m+1); sf = lambda v: K.ω @ betainc((m-j+1.)[:, None], (1.*j)[:, None], np.asarray(v)[None, :])
        qh = genpareto.isf(inv_sf(sf, s_), xh, scale=sh)
        out.append((rep,h,xi,n,cens,k,model,m,conv,*qh,np.max(np.abs(sf(G(qs))-np.array([S10,S05,S01])))))
    return out
if __name__ == "__main__":
    src, dst = sys.argv[1:3]; lo, hi, w = (int(v) for v in (sys.argv[3:]+["0","499","6"][len(sys.argv)-3:]))
    d = pd.read_csv(src, on_bad_lines="skip"); d = d[d.rep.between(lo, hi)]
    J = [(k, g[["model","m","xi_hat","sigma_hat","S10","S05","S01","converged"]].values.tolist()) for k, g in d.groupby(KEY)]
    with Pool(w) as p: r = sum(p.imap_unordered(one, J, chunksize=50), [])
    r = pd.DataFrame(r, columns=KEY+["model","m","converged","q95","q99","q999","chk"])
    T = {(h, x): tq(h, x)[0] for h, x in {(a, b) for a, b in zip(r.H, r.xi)}}
    for i, c in enumerate(["q95","q99","q999"]): r["r"+c[1:]] = np.log(r[c]/[T[a, b][i] for a, b in zip(r.H, r.xi)])
    r.to_csv(dst, index=False); print(len(r), "fits; largest mismatch with saved survival", r.chk.max(), "; >1e-6:", (r.chk > 1e-6).sum(), "; nonfinite q999", (~np.isfinite(r.q999)).sum())
