#!/usr/bin/env python3
"""
Nonparametric bootstrap for the real-data applications (Section 5).

Each resample draws n (time, event) pairs with replacement from the original
data (Efron, 1981), refits the Beta, Bernstein (m=10) and histogram (m=10) EGP
models, and records the estimates of xi and sigma, the number of iterations and
whether the fit converged within --max-iter updates.
Bootstrap standard errors (standard deviation of the replicates) are printed and
all replicates are saved to a csv.

Bladder data: placebo (rx=1) and thiotepa (rx=2) groups, resampled separately.
Colon cancer data: death from any cause, the three arms pooled (see applications.py).
Since the three models are refitted to the same resamples, bootstrap standard errors
of the differences between their estimates of xi are also printed.

Usage:  python bootstrap.py [--B 1000] [--cores 24] [--out boot.csv] [--max-iter 101]
"""
import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import CensoredData

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from egpd import Semi_Ext_Gen_Pareto  # noqa: E402

CFG = {"max_iter": 101}
KERNELS = ("Beta", "Bernstein", "Histogram")
DATA = {}


def first_episode(df, id_col, order_col, time_col):
    df = df.sort_values([id_col, order_col]).copy()
    df["enum_"] = df.groupby(id_col).cumcount() + 1
    df["prev_stop"] = df.groupby(id_col)[time_col].shift(fill_value=0)
    df["duration"] = df[time_col] - df["prev_stop"]
    zero_seen = df["duration"].eq(0).groupby(df[id_col]).cumsum()
    df = df[zero_seen == 0]
    return df[df["enum_"] == 1]


def bladder(rx):
    df = pd.read_csv(os.path.join(HERE, "..", "data", "bladder.csv"))
    df = first_episode(df, "id", "enum", "stop")
    df = df[df["rx"] == rx].dropna(subset=["event", "duration"])
    return df["duration"].to_numpy() / 30, df["event"].to_numpy()


def colon():
    df = pd.read_csv(os.path.join(HERE, "..", "data", "colon.csv"))
    df = df[(df["etype"] == 2) & (df["time"] > 0)]
    return df["time"].to_numpy() / 30.44, df["status"].to_numpy()


def fit(t, e, kernel):
    data = CensoredData(uncensored=t[e == 1], right=t[e == 0])
    m = Semi_Ext_Gen_Pareto()
    if kernel == "Beta":
        m.fit(data, kernel="Beta", max_iter=CFG["max_iter"])
    else:
        m.fit(data, m=10, kernel=kernel, max_iter=CFG["max_iter"])
    xi, _, sigma = m.Ѳ[-1]
    return xi, sigma, len(m.Ѳ) - 1, int(m.converged)


def job(args):
    name, seed, kernel, b = args
    t, e = DATA[name]
    if b > 0:  # b = 0 is the fit to the original data
        i = np.random.default_rng([seed, b]).integers(0, len(t), len(t))
        t, e = t[i], e[i]
    try:
        return (name, kernel, b) + fit(t, e, kernel)
    except Exception:
        return (name, kernel, b, np.nan, np.nan, -1, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="bootstrap_replicates.csv")
    ap.add_argument("--max-iter", type=int, default=101,
                    help="maximum number of updates of (xi, sigma) per fit")
    a = ap.parse_args()
    CFG["max_iter"] = a.max_iter

    DATA["Bladder placebo"] = bladder(1)
    DATA["Bladder thiotepa"] = bladder(2)
    DATA["Colon death"] = colon()
    # fixed seeds per dataset (seed 3 was used by a dataset no longer included)
    seeds = {"Bladder placebo": 1, "Bladder thiotepa": 2, "Colon death": 4}
    jobs = [(name, seeds[name], k, b) for name in DATA for k in KERNELS
            for b in range(a.B + 1)]
    # longest jobs (colon) first, for better load balancing
    jobs.sort(key=lambda j: -len(DATA[j[0]][0]))

    t0 = time.time()
    with Pool(a.cores) as p:
        res = p.map(job, jobs, chunksize=1)
    df = pd.DataFrame(res, columns=["data", "kernel", "b", "xi", "sigma", "iters", "converged"])
    df = df.sort_values(["data", "kernel", "b"])
    df.to_csv(a.out, index=False)
    print(f"{len(jobs)} fits in {(time.time() - t0) / 60:.1f} min; replicates in {a.out}\n")

    print(f"{'data':17s} {'kernel':9s} {'n':>5s} {'xi_hat':>8s} {'SE':>8s} {'sigma_hat':>10s} {'SE':>9s} "
          f"{'failed':>6s} {'not_conv':>8s} {'conv0':>5s}")
    for name in DATA:
        for k in KERNELS:
            g = df[(df.data == name) & (df.kernel == k)]
            est = g[g.b == 0].iloc[0]
            bs = g[g.b > 0]
            ok = bs.dropna(subset=["xi"])
            print(f"{name:17s} {k:9s} {len(DATA[name][0]):5d} {est.xi:8.4f} {ok.xi.std():8.4f} "
                  f"{est.sigma:10.4f} {ok.sigma.std():9.4f} "
                  f"{bs.xi.isna().sum():6d} {(ok.converged == 0).sum():8d} {int(est.converged):5d}")

    print("\nDifferences between estimates of xi (same resamples):")
    for name in DATA:
        g = df[df.data == name]
        est = g[g.b == 0].set_index("kernel").xi
        w = g[g.b > 0].pivot(index="b", columns="kernel", values="xi")
        for k1, k2 in [("Beta", "Bernstein"), ("Beta", "Histogram"), ("Histogram", "Bernstein")]:
            d, se = est[k1] - est[k2], (w[k1] - w[k2]).std()
            print(f"  {name:17s} {k1}-{k2:10s} diff={d:8.4f} SE={se:8.4f} diff/SE={d / se:6.2f}")


if __name__ == "__main__":
    main()
