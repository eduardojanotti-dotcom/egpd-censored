"""Bayesian Bernstein EGPD for the applications (long chains, two priors for xi). Saves results/applications_bayes.csv (summaries used in
the paper) and results/applications_bayes_curves.npz (survival curves and posterior mean of h under the N(0,1) prior, for Figure 3)."""
import os, sys; B = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [B, B+"/../simulation_misspecified"]
import tail_summaries as A, bayes_bern as Y, run_bayes as RB, numpy as np, pandas as pd
from multiprocessing import Pool
def go(a):
    n, sd = a; t, d = A.DATA[n]; dr, q, rh = Y.fit(t, d, warm=12000, keep=1000, thin=40, chains=2, seed=5, psd=sd)
    T = t.max(); x = np.linspace(T/100, 2*T, 200); S = RB.surv(dr, np.r_[x, T, 2*T]); f = lambda v: np.quantile(v, [.5, .025, .975])
    row = dict(data=n, prior_sd=sd, rhat=rh); v = dict(xi=dr[:, 1], S_T=S[:, -2], S_2T=S[:, -1], q99=np.exp(q[:, 1]), q999=np.exp(q[:, 2]), S_2T_given_T=S[:, -1]/S[:, -2])
    for k, z in v.items(): row[k], row[k+"_l"], row[k+"_u"] = f(z)
    row["P_xi_below_0"] = (dr[:, 1] < 0).mean()
    return row, (x, np.quantile(S[:, :-2], [.5, .025, .975], axis=0), dr[:, 2:].mean(0))
if __name__ == "__main__":
    with Pool(3) as p: r = p.map(go, [(n, sd) for sd in (1., 3.) for n in A.DATA], chunksize=1)
    o = pd.DataFrame([a for a, _ in r]); o.to_csv(B+"/../results/applications_bayes.csv", index=False); pd.set_option("display.width", 220, "display.max_columns", 40); print(o.T.to_string())
    np.savez(B+"/../results/applications_bayes_curves.npz", **{f"{j}_{k}": c[i] for j, (_, c) in enumerate(r[:3]) for i, k in enumerate("xSw")})
