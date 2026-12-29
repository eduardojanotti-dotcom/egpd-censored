"""Bayesian Bernstein EGPD (m=10) on the datasets of the main study (same seeds). Resumable by replication.
Fits with R-hat > 1.05 are repeated once with chains four times longer. usage: run_bayes.py OUT REPS WORKERS"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, zlib, time, warnings, csv; import numpy as np, pandas as pd, run_nongpd as R, bayes_bern as Y
from itertools import product; from multiprocessing import Pool; from scipy.stats import genpareto
P = np.array([.95, .99, .999]); M = 10; C = Y.binoms(M)
HEAD = "rep H xi n cens ctype".split()+[a+b for a in ("xi_", "r95_", "r99_", "r999_", "S2_") for b in "lmu"]+["Strue_2max", "bulk_err", "rhat1", "rhat", "longer", "secs"]
def surv(dr, y):
    B = np.empty((len(y), M)); z = np.zeros(len(y), bool); o = np.empty((len(dr), len(y)))
    for i, r in enumerate(dr):
        if np.isfinite(Y.basis(r[0], r[1], y, z, C, B)): o[i] = B@r[2:]
        else:
            for j in range(len(y)): o[i, j] = (B[j:j+1]@r[2:])[0] if np.isfinite(Y.basis(r[0], r[1], y[j:j+1], z[:1], C, B[j:j+1])) else 0.  # beyond a finite endpoint
    return o
def one(j):
    warnings.filterwarnings("ignore"); rep, h, xi, n, cens, k, s = j; T = time.time()
    g = np.random.default_rng([rep, n, int(100*xi), int(100*cens), zlib.crc32((h+k).encode())])
    x = genpareto.ppf(R.h_inv(h, g.uniform(size=n)), xi); c = g.uniform(0, s, n) if k == "unif" else g.exponential(s, n)
    t, d = np.minimum(x, c), x <= c
    try:
        dr, q, r1 = Y.fit(t, d, warm=3000, keep=500, thin=16, seed=rep+1); rh = r1; lg = not r1 <= 1.05
        if lg: dr, q, rh = Y.fit(t, d, warm=12000, keep=500, thin=64, seed=rep+10001)
        q = q-np.log(genpareto.ppf(R.h_inv(h, P), xi)); f = lambda v: np.quantile(v, [.025, .5, .975])
        y = np.r_[np.quantile(t, np.linspace(.02, .98, 49)), 2*t.max()]; S = surv(dr, y); St = R.true_sf(h, y, xi)
        return (rep, h, xi, n, cens, k, *f(dr[:, 1]), *f(q[:, 0]), *f(q[:, 1]), *f(q[:, 2]), *f(S[:, -1]), St[-1], np.abs(S[:, :-1].mean(0)-St[:-1]).mean(), r1, rh, int(lg), time.time()-T)
    except Exception as e: return (rep, h, xi, n, cens, k, *["nan"]*20, time.time()-T)
if __name__ == "__main__":
    o, reps, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); scen = list(product(R.H, [.5, 1.], [1000, 500, 100], [.25, .5], ["unif", "exp"])); scen.sort(key=lambda s: -s[2])
    sc = {(h, x, c, k): R.sigma_c(h, x, c, k) for h, x, _, c, k in scen}; done = set()
    if os.path.exists(o):
        a = pd.read_csv(o, on_bad_lines="skip"); z = a.groupby("rep").size(); done = set(z[z == len(scen)].index); a[a.rep.isin(done)].to_csv(o, index=False)
    else: csv.writer(open(o, "w", newline="")).writerow(HEAD)
    todo = [r for r in range(reps) if r not in done]; T = time.time()
    J = [(r, h, x, n, c, k, sc[h, x, c, k]) for r in todo for h, x, n, c, k in scen]
    with Pool(w) as p, open(o, "a", newline="") as f:
        W = csv.writer(f)
        for i, r in enumerate(p.imap_unordered(one, J), 1):
            W.writerow(r)
            if i % 120 == 0: f.flush(); print(i, "of", len(J), "fits,", round((time.time()-T)/60, 1), "min", flush=True)
    print("done")
