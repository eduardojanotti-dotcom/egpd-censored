"""Compare compiled and original fits on identical data (run as: check_fastfit.py)."""
import sys, warnings, time, itertools, multiprocessing as mp
import numpy as np, run_nongpd as R, fastfit as F
def job(a):
    warnings.filterwarnings("ignore")
    h, xi, n, cens, ker = a
    rng = np.random.default_rng(abs(hash((xi, n, cens)))%2**32)
    x = R.genpareto.ppf(R.h_inv(h, rng.uniform(size=n)), xi); c = rng.uniform(0, R.sigma_c(h, xi, cens), n)
    t, d = np.minimum(x, c), x <= c; D = R.CensoredData(uncensored=t[d], right=t[~d]); out = []
    R_M = F.M; orig = (F.genpareto, F.beta)
    for fast in (0, 1):
        if fast: F.install()
        else: R_M.genpareto, R_M.beta = orig
        m = F.M.Semi_Ext_Gen_Pareto(); t0 = time.time()
        try: e = m.fit(D, kernel=ker, max_iter=15, **({} if ker == "Beta" else {"m": 10})); e = (e[0], e[2], len(m.Ѳ))
        except Exception as ex: e = (np.nan, np.nan, 0)
        out.append((*e, time.time()-t0))
    return a, out
if __name__ == "__main__":
    J = list(itertools.product(R.H, [.5, 1.], [100, 500], [.25, .5], ["Beta", "Bernstein", "Histogram"]))
    with mp.Pool(16) as p: res = p.map(job, J, chunksize=2)
    A = np.array([r[1] for r in res]); dif = np.abs(A[:, 0, :2]-A[:, 1, :2])/(1+np.abs(A[:, 0, :2]))
    print("datasets x models", len(J), "| max rel diff xi, sigma:", np.nanmax(dif, 0), "| >1e-3:", (dif > 1e-3).any(1).sum(),
          "| failures orig/fast", np.isnan(A[:, :, 0]).sum(0), "| time per fit orig/fast", A[:, :, 3].mean(0), "| iters equal", (A[:, 0, 2] == A[:, 1, 2]).mean())
    for i in np.argsort(-np.nan_to_num(dif[:, 0]))[:5]: print(res[i])
