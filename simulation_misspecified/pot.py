"""Peaks-over-threshold baseline on the same simulated datasets (same seeds as run_nongpd.py).
Threshold u = empirical (1-f) quantile of the observed times, f = 0.10, 0.25; censored GPD ML on the
exceedances (xi > -1, needs >= 5 observed events); S(u) from Kaplan-Meier;
quantile p: u + GPD^-1(1-(1-p)/S(u)), or the Kaplan-Meier quantile if it lies below u.
usage: pot.py OUT [first_rep last_rep workers]"""
import sys, zlib, warnings
from itertools import product
from multiprocessing import Pool
import numpy as np, pandas as pd, run_nongpd as R, fastfit as F
from scipy.stats import genpareto
P = [.95, .99, .999]; MIN_EVENTS = 5
def obj(p, u, r): return 1e10 if p[0] <= -1 else F.nll_gpd(np.array([p[0], np.exp(p[1])]), u, r)
def fit(e, d):
    m = np.log(e.sum()/d.sum())                                   # exponential ML scale
    fs = [R.minimize(obj, [x0, m-x0/2], args=(e[d], e[~d]), method="Nelder-Mead",
          options=dict(xatol=1e-5, fatol=1e-7, maxiter=2000)) for x0 in (.1, 1., -.3)]
    b = min(fs, key=lambda r: r.fun); return b.x[0], np.exp(b.x[1])
def pot(t, d, f):
    o = np.argsort(t, kind="stable"); t, d = t[o], d[o]; n = len(t); k = int(round(f*n)); u = t[n-k-1]
    S = np.cumprod(1-d/(n-np.arange(n))); Su = S[n-k-1]; e, de = t[n-k:]-u, d[n-k:]
    if de.sum() < MIN_EVENTS: return [np.nan]*5+[int(de.sum()), Su]
    xi, s = fit(e, de)
    q = [t[np.argmax(S <= 1-p)] if Su <= 1-p else u+genpareto.isf((1-p)/Su, xi, scale=s) for p in P]
    return [xi, s, *q, int(de.sum()), Su]
def one(j):
    warnings.filterwarnings("ignore"); rep, h, xi, n, cens, k, s = j
    rng = np.random.default_rng([rep, n, int(100*xi), int(100*cens), zlib.crc32((h+k).encode())])
    x = genpareto.ppf(R.h_inv(h, rng.uniform(size=n)), xi)
    c = rng.uniform(0, s, n) if k == "unif" else rng.exponential(s, n)
    t, d = np.minimum(x, c), x <= c
    return [(rep, h, xi, n, cens, k, d.mean(), f"POT{int(100*f)}", *pot(t, d, f)) for f in (.10, .25)]
if __name__ == "__main__":
    lo, hi, w = (int(v) for v in (sys.argv[2:]+["0", "499", "4"][len(sys.argv)-2:]))
    sc = {k: R.sigma_c(*k) for k in product(R.H, [.5, 1.], [.25, .5], ["unif", "exp"])}
    J = [(r, h, x, n, c, k, sc[h, x, c, k]) for r in range(lo, hi+1) for h, x, n, c, k in
         product(R.H, [.5, 1.], [100, 500, 1000], [.25, .5], ["unif", "exp"])]
    with Pool(w) as p: r = sum(p.imap_unordered(one, J, chunksize=50), [])
    r = pd.DataFrame(r, columns="rep H xi n cens ctype events mod xi_hat sigma_hat q95 q99 q999 k_events Su".split())
    T = {(h, x): genpareto.ppf(R.h_inv(h, np.array(P)), x) for h, x in product(R.H, [.5, 1.])}
    for i, c in enumerate(["q95", "q99", "q999"]): r["r"+c[1:]] = np.log(r[c]/[T[a, b][i] for a, b in zip(r.H, r.xi)])
    r.to_csv(sys.argv[1], index=False); print(len(r), "fits")
