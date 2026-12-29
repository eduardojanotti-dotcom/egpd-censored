"""Applications: tail index, survival at twice the longest follow-up and extreme quantiles, with
bootstrap standard errors. EGPD (sigma, xi) of each replicate come from results/applications_bootstrap.csv.gz
(produced by bootstrap.py; same resampling seeds); H is re-estimated at those values; POT25 is refitted.
All times are in months."""
import sys, os, warnings, functools
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "")
sys.path[:0] = [B+"simulation_misspecified", B]
import numpy as np, pandas as pd, run_nongpd as R, quantiles as Q, pot as PT, fastfit as F
from multiprocessing import Pool
from scipy.stats import genpareto
from scipy.special import betainc
from scipy.optimize import minimize
def first_episode(df):
    df = df.sort_values(["id", "enum"]).copy(); df["e_"] = df.groupby("id").cumcount()+1
    df["dur"] = df["stop"]-df.groupby("id")["stop"].shift(fill_value=0)
    return df[(df.dur.eq(0).groupby(df.id).cumsum() == 0) & (df.e_ == 1)]
def bladder(rx):
    d = first_episode(pd.read_csv(B+"data/bladder.csv")); d = d[d.rx == rx].dropna(subset=["event", "dur"])
    return d.dur.to_numpy(float), d.event.to_numpy() == 1
def colon():
    d = pd.read_csv(B+"data/colon.csv"); d = d[(d.etype == 2) & (d.time > 0)]
    return d.time.to_numpy()/30.44, d.status.to_numpy() == 1
DATA = {"Bladder placebo": bladder(1), "Bladder thiotepa": bladder(2), "Colon death": colon()}
SEED = {"Bladder placebo": 1, "Bladder thiotepa": 2, "Colon death": 4}
PR = np.array([.95, .99, .999]); M = 10
def sfv(t, d, xi, s, k):
    """survival as a function of v = 1-G(t), and H object"""
    Z = genpareto.cdf(t, xi, scale=s); K = R.KERNEL[k]()
    K.fit(R.CensoredData(uncensored=Z[d], right=Z[~d]), **({} if k == "Beta" else {"m": M}))
    if k == "Beta": return (lambda v: -np.expm1(K.a*np.log1p(-np.minimum(v, 1-1e-16)))), K
    if k == "Histogram":
        a, w = K.ω[-1]/K.widths[-1], K.widths[-1]
        return (lambda v: np.where(np.asarray(v) <= w, a*np.asarray(v), 1-K.cdf(1-np.asarray(v)))), K
    j = np.arange(1, M+1)
    return (lambda v: K.ω @ betainc((M-j+1.)[:, None], (1.*j)[:, None], np.atleast_1d(v)[None, :])), K
def summ(name, k, b, xi, s):
    warnings.filterwarnings("ignore"); t, d = DATA[name]; h = 2*t.max()
    if b: i = np.random.default_rng([SEED[name], b]).integers(0, len(t), len(t)); t, d = t[i], d[i]
    try:
        if k == "POT25":
            o = np.argsort(t, kind="stable"); n = len(t); r = PT.pot(t, d, .25); xi, s = r[0], r[1]
            u = t[o][n-int(round(.25*n))-1]
            return (name, k, b, xi, s, r[6]*genpareto.sf(h-u, xi, scale=s), *r[2:5], r[5])
        f, _ = sfv(t, d, xi, s, k); q = genpareto.isf(Q.inv_sf(f, 1-PR), xi, scale=s)
        return (name, k, b, xi, s, float(np.ravel(f(np.array([genpareto.sf(h, xi, scale=s)])))[0]), *q, d.sum())
    except Exception: return (name, k, b, *[np.nan]*7)
def job(a): return summ(*a)
if __name__ == "__main__":
    z = pd.read_csv(B+"results/applications_bootstrap.csv.gz")
    J = [(n, k, b, x, s) for n, k, b, x, s in zip(z.data, z.kernel, z.b, z.xi, z.sigma)]
    J += [(n, "POT25", b, 0, 0) for n in DATA for b in range(1001)]
    with Pool(6) as p: r = pd.DataFrame(p.map(job, J, chunksize=20), columns="data kernel b xi sigma S2 q95 q99 q999 ev".split())
    r.to_csv(B+"results/applications_tail_summaries.csv.gz", index=False)
    for n, (t, d) in DATA.items():
        print("\n", n, "n", len(t), "events", d.sum(), "max", t.max(), "2max", 2*t.max())
        for k in ["Beta", "Bernstein", "Histogram", "POT25"]:
            g = r[(r.data == n) & (r.kernel == k)]; e = g[g.b == 0].iloc[0]; g = g[g.b > 0]; ok = g[g.xi.notna()]
            l = lambda c: np.log10(ok[c].replace(np.inf, np.nan))
            print(f"{k:9s} xi {e.xi:.4f} ({ok.xi.std():.4f}) sig {e.sigma:.3f} ({ok.sigma.std():.3f}) S2 {e.S2:.3f} ({ok.S2.std():.3f}) "
                  f"q95 {e.q95:.4g} q99 {e.q99:.4g} log10 {np.log10(e.q99):.2f} ({l('q99').std():.2f}) q999 {e.q999:.4g} log10 {np.log10(e.q999):.2f} ({l('q999').std():.2f}) ev {e.ev} fail {len(g)-len(ok)} inf {np.isinf(ok.q999).sum()}")
