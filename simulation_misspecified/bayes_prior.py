"""Bayesian Bernstein on the datasets of the main study (same seeds). usage: bayes_prior.py OUT lo hi workers psd n..."""
import sys, zlib, time, warnings; import numpy as np, pandas as pd, run_nongpd as R, bayes_bern as Y
from itertools import product; from multiprocessing import Pool; from scipy.stats import genpareto
P = np.array([.95, .99, .999])
def one(j):
    warnings.filterwarnings("ignore"); rep, h, xi, n, cens, k, s, psd = j; T = time.time()
    g = np.random.default_rng([rep, n, int(100*xi), int(100*cens), zlib.crc32((h+k).encode())])
    x = genpareto.ppf(R.h_inv(h, g.uniform(size=n)), xi); c = g.uniform(0, s, n) if k == "unif" else g.exponential(s, n)
    t, d = np.minimum(x, c), x <= c; dr, q, rh = Y.fit(t, d, warm=3000, keep=500, thin=16, seed=rep+1, psd=psd)
    q = q-np.log(genpareto.ppf(R.h_inv(h, P), xi)); f = lambda v: np.quantile(v, [.025, .5, .975])
    return (rep, h, xi, n, cens, k, *f(dr[:, 1]), *f(q[:, 0]), *f(q[:, 1]), *f(q[:, 2]), rh, time.time()-T)
if __name__ == "__main__":
    o, lo, hi, w, psd = sys.argv[1], *map(int, sys.argv[2:5]), float(sys.argv[5]); N = [int(v) for v in sys.argv[6:]]
    J = [(r, h, x, n, c, k, R.sigma_c(h, x, c, k), psd) for h, x, n, c, k in product(R.H, [.5, 1.], N, [.25, .5], ["unif", "exp"]) for r in range(lo, hi+1)]
    with Pool(w) as p: r = p.map(one, J, chunksize=4)
    pd.DataFrame(r, columns="rep H xi n cens ctype".split()+[a+b for a in ("xi_", "r95_", "r99_", "r999_") for b in "lmu"]+["rhat", "secs"]).to_csv(o, index=False)
