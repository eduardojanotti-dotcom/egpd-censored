"""Checks: basis vs scipy, quantiles vs scipy, timing/R-hat, simulation-based calibration (n=60, 25-50% censoring)."""
import numpy as np, time, bayes_bern as Y
from multiprocessing import Pool
from scipy.stats import beta, genpareto, kstest
m = 10; C = Y.binoms(m); P = np.array([.95, .99, .999])
def sbc(s):
    g = np.random.default_rng([77, s]); ls, xi = 2*g.normal(), g.normal(); w = g.dirichlet(np.ones(m)); n = 60
    z = g.beta(1+(k := g.choice(m, n, p=w)), m-k); x = genpareto.isf(g.beta(m-k, 1+k) if False else 1-z, xi, scale=np.exp(ls))
    c = g.uniform(0, 3*np.exp(ls), n); t, d = np.minimum(x, c), x <= c
    dr, q, rh = Y.fit(t, d, l0=0.0, seed=s+1, warm=2000, keep=250, thin=16)
    tq = Y.quant(np.r_[ls, xi, w][None], C, P)[0]
    return [(dr[:, 0] < ls).mean(), (dr[:, 1] < xi).mean(), (dr[:, -1] < w[-1]).mean(), (dr[:, 2] < w[0]).mean(), (q[:, 1] < tq[1]).mean(), rh]
if __name__ == "__main__":
    t = np.array([.3, 2., 5.]); B = np.empty((3, m)); a = Y.basis(.2, .4, t, np.array([True, False, True]), C, B); G = genpareto.cdf(t, .4, scale=np.exp(.2)); k = np.arange(1, m+1)
    print("basis err", abs(B[0]-beta.pdf(G[0], k, m-k+1)).max(), abs(B[1]-beta.sf(G[1], k, m-k+1)).max(), abs(a-genpareto.logpdf(t[[0, 2]], .4, scale=np.exp(.2)).sum()))
    w = np.random.default_rng(0).dirichlet(np.ones(m)); q = np.exp(Y.quant(np.r_[.2, .4, w][None], C, P)[0]); print("quantile err", [1-(w*beta.cdf(genpareto.cdf(x, .4, scale=np.exp(.2)), k, m-k+1)).sum() for x in q])
    g = np.random.default_rng(3)
    for n in (100, 500, 1000):
        x = genpareto.ppf(g.uniform(size=n)**(1/3), .5); c = g.uniform(0, 8, n); T = time.time(); dr, q, rh = Y.fit(np.minimum(x, c), x <= c); print(n, "secs", round(time.time()-T, 2), "rhat", round(rh, 3), "xi", np.quantile(dr[:, 1], [.025, .5, .975]).round(2), "q99", np.exp(np.quantile(q[:, 1], [.025, .5, .975])).round(1), "true", genpareto.ppf(.99**(1/3), .5).round(1))
    T = time.time()
    with Pool(6) as p: r = np.array(p.map(sbc, range(400), chunksize=5))
    print("SBC secs", round(time.time()-T), "KS p-values (ls, xi, w_m, w_1, q99)", [round(kstest(r[:, j], "uniform").pvalue, 3) for j in range(5)], "95% coverage", ((r[:, :5] > .025) & (r[:, :5] < .975)).mean(0), "rhat>1.05", (r[:, 5] > 1.05).mean(), "max", r[:, 5].max())
