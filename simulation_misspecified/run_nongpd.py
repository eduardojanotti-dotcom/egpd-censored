#!/usr/bin/env python3
"""Event times X = G^-1(H^-1(U)) with H inside and outside the Beta(kappa,1) family.

All H have a finite positive density at u=1, so the true tail index is xi.
Censoring is uniform (xi_c=-1) or exponential (xi_c=0), its scale calibrated to the target proportion.
The run is resumable: replications already complete in --out are skipped.
Fits: gpd0 (plain censored GPD MLE = starting value of the algorithm), beta (iterative),
betaML (direct censored ML of the same Beta model), bern/hist (iterative, m bins).
H is re-estimated at the final theta, as in Algorithm 1 of the paper.
"""
import argparse, csv, os, sys, time, warnings, zlib
from itertools import product
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import CensoredData, beta, genpareto
from egpd.models import (Semi_Ext_Gen_Pareto, Beta_one_parameter,
                         Bernstein_interval_Censored, Histogram_interval_Censored)

H = {
    "identity":   lambda u: u,                                         # GPD (control)
    "power3":     lambda u: u**3,                                      # Beta family (control)
    "powermix":   lambda u: 0.5*u**0.5 + 0.5*u**5,                     # power mixture
    "earlyhump":  lambda u: 0.5*u + 0.5*beta.cdf(u, 2, 5),             # extra mass, early times
    "latehump":   lambda u: 0.5*u + 0.5*beta.cdf(u, 5, 2),             # extra mass, late times
    "bimodal":    lambda u: (u + beta.cdf(u, 3, 10) + beta.cdf(u, 10, 3))/3,  # extra mass, early and late times
}
if os.environ.get("SHAPES"):                                           # restrict a run, e.g. SHAPES=bimodal
    H = {k: H[k] for k in os.environ["SHAPES"].split(",")}
GRID = np.concatenate([np.linspace(0, .99, 20001), 1-np.geomspace(1e-2, 1e-12, 20000)])
def h_inv(name, p):
    return np.interp(p, H[name](GRID), GRID)
def true_sf(name, t, xi):
    return 1 - H[name](genpareto.cdf(t, xi))
def sigma_c(name, xi, cens, ctype='unif'):
    x = genpareto.ppf(h_inv(name, (np.arange(20000)+.5)/20000), xi)
    pc = (lambda y: np.minimum(y, 1)) if ctype == "unif" else (lambda y: -np.expm1(-y))
    f = lambda ls: np.mean(pc(x/np.exp(ls))) - cens                    # P(C < X)
    return np.exp(brentq(f, -10, 20))

import fastfit
fastfit.install()                      # same estimates as egpd.models, faster (check_fastfit.py)
KERNEL = {"Beta": Beta_one_parameter, "Bernstein": Bernstein_interval_Censored,
          "Histogram": Histogram_interval_Censored}
def beta_ml(t, d, starts):
    fits = [minimize(fastfit.nll_egp, np.array(s, float), args=(t[d], t[~d]), method="Nelder-Mead",
            options=dict(maxiter=4000, maxfev=4000, xatol=1e-5, fatol=1e-6)) for s in starts]
    r = min(fits, key=lambda r: r.fun)
    return np.exp(r.x[0]), np.exp(r.x[1]), r.x[2], r.success

SURV = [0.10, 0.05, 0.01]
HEAD = ["rep","H","xi","n","cens","ctype","events","model","m","xi_hat","sigma_hat","converged","iters",
        "bulk_err","S10","S05","S01","Strue_2max","S_2max","secs"]
def one(job):
    warnings.filterwarnings("ignore")
    rep, name, xi, n, cens, ctype, sc = job
    rng = np.random.default_rng([rep, n, int(100*xi), int(100*cens), zlib.crc32((name+ctype).encode())])
    x = genpareto.ppf(h_inv(name, rng.uniform(size=n)), xi); c = rng.uniform(0, sc, n) if ctype == 'unif' else rng.exponential(sc, n)
    t, d = np.minimum(x, c), x <= c
    data = CensoredData(uncensored=t[d], right=t[~d])
    q = genpareto.ppf(h_inv(name, 1-np.array(SURV)), xi)
    tb = np.quantile(t, np.linspace(.02, .98, 49)); far = 2*t.max()
    Sb, Sf = true_sf(name, tb, xi), float(true_sf(name, far, xi))
    out, base = [], [rep, name, xi, n, cens, ctype, d.mean()]
    def add(model, m, xh, sh, conv, it, sf, t0):
        out.append(base+[model, m, xh, sh, conv, it, np.mean(np.abs(sf(tb)-Sb)),
                   *sf(q), Sf, float(sf(np.array([far]))[0]), time.time()-t0])
    first = None
    for ker, m in [("Beta",0),("Bernstein",10),("Histogram",10),("Bernstein",20),("Histogram",20)]:
        t0 = time.time()
        try:
            M = Semi_Ext_Gen_Pareto(); kw = {"m": m} if m else {}
            M.fit(data, kernel=ker, **kw)
            if first is None:
                first = M.Ѳ[0]
                add("gpd0", 0, first[0], first[2], True, 0,
                    lambda y: genpareto.sf(y, first[0], scale=first[2]), t0)
            xh, _, sh = M.Ѳ[-1]
            Z = genpareto.cdf(t, xh, scale=sh); K = KERNEL[ker]()
            K.fit(CensoredData(uncensored=Z[d], right=Z[~d]), **kw)
            add(ker, m, xh, sh, M.converged, len(M.Ѳ)-1,
                lambda y: 1-K.cdf(genpareto.cdf(y, xh, scale=sh)), t0)
        except Exception as e:
            out.append(base+[ker, m]+[None]*2+[False]+[None]*7+[time.time()-t0])
    t0 = time.time()
    s0, x0 = (first[2], first[0]) if first else (np.median(t), .5)
    k, s, xh, ok = beta_ml(t, d, [[0, np.log(s0), x0], [1, np.log(s0/2), .5]])
    add("BetaML", 0, xh, s, ok, 0, lambda y: 1-genpareto.cdf(y, xh, scale=s)**k, t0)
    return out

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--reps", type=int, default=500)
    a.add_argument("--workers", type=int, default=6); a.add_argument("--out", default="full.csv")
    a.add_argument("--n", type=int, nargs="+", default=[100, 500, 1000])
    a = a.parse_args()
    scen = list(product(H, [.5, 1.], a.n, [.25, .5], ["unif", "exp"]))
    sc = {(h, xi, c, k): sigma_c(h, xi, c, k) for h, xi, _, c, k in scen}
    per_rep, done = 7*len(scen), set()
    if os.path.exists(a.out):
        old = pd.read_csv(a.out, on_bad_lines="skip"); size = old.groupby("rep").size()
        done = set(size[size == per_rep].index)
        old[old.rep.isin(done)].to_csv(a.out, index=False)              # drop unfinished replications
    else:
        with open(a.out, "w", newline="") as f: csv.writer(f).writerow(HEAD)
    todo = [r for r in range(a.reps) if r not in done]; T = time.time()
    with Pool(a.workers) as p, open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        for i, r in enumerate(todo, 1):
            jobs = [(r, h, xi, n, c, k, sc[h, xi, c, k]) for h, xi, n, c, k in scen]
            for o in p.imap_unordered(one, jobs): w.writerows(o)
            f.flush()
            if i % 10 == 0 or i == 1: print(i, "of", len(todo), "reps,", round((time.time()-T)/60, 1), "min", flush=True)
    print("done")
