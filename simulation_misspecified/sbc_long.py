"""Simulation-based calibration of the Bayesian sampler with the chain lengths of the study."""
import numpy as np, bayes_check as K, bayes_bern as Y
from multiprocessing import Pool
f0 = Y.fit
def f(t, d, **a): a.update(warm=10000, keep=500, thin=80); return f0(t, d, **a)
Y.fit = f
if __name__ == "__main__":
    with Pool(2) as p: r = np.array(p.map(K.sbc, range(400), chunksize=5))
    c = (r[:, :5] > .025) & (r[:, :5] < .975); g = r[:, 5] < 1.05
    print("long chains: coverage", c.mean(0).round(3), "rhat>1.05", 1-g.mean(), "coverage where rhat<1.05", c[g].mean(0).round(3), "KS", [round(K.kstest(r[:, j], "uniform").pvalue, 3) for j in range(5)])
