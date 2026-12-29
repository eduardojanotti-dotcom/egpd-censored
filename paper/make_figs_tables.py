"""Figures (PDF + 300 dpi TIFF) and LaTeX tables of the paper, generated from the stored results."""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ""); sys.path[:0] = [B+"applications", B+"simulation_misspecified"]
import run_nongpd as R, tail_summaries as A
from scipy.stats import beta, genpareto
from scipy.optimize import minimize
S = B+"results/"; os.makedirs("figs", exist_ok=True); os.makedirs("tabs", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
    "axes.linewidth": .6, "xtick.color": "#444", "ytick.color": "#444", "font.family": "DejaVu Sans", "pdf.fonttype": 42})
C = {"Beta": ("#257de0", "o", "-"), "Bernstein": ("#f47230", "s", (0, (1, 1))), "Histogram": ("#00b894", "^", (0, (5, 2))),
     "POT": ("#6a4ce2", "D", "-."), "GPD": ("#555555", "v", "-"), "Bayes": ("#8b1a1a", "h", (0, (4, 1, 1, 1)))}
SH = ["identity", "power3", "earlyhump", "latehump", "bimodal", "powermix"]
LAB = dict(zip(SH, ["Identity", "Cubic", "Early hump", "Late hump", "Bimodal", "Power mixture"]))
def save(f, n):
    f.savefig(f"figs/{n}.pdf", bbox_inches="tight"); f.savefig(f"figs/{n}.tiff", dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    f.savefig(f"figs/{n}.png", dpi=110, bbox_inches="tight"); plt.close(f)
# ---- Figure 1: perturbation densities
u = np.linspace(1e-3, 1, 2000)
hd = {"identity": 1+0*u, "power3": 3*u**2, "earlyhump": .5+.5*beta.pdf(u, 2, 5), "latehump": .5+.5*beta.pdf(u, 5, 2), "bimodal": (1+beta.pdf(u, 3, 10)+beta.pdf(u, 10, 3))/3, "powermix": .25*u**-.5+2.5*u**4}
f, ax = plt.subplots(1, 6, figsize=(7.4, 1.55), sharey=True)
for a, s in zip(ax, SH):
    a.plot(u, hd[s], color="#257de0", lw=1.6); a.set_title(LAB[s], fontsize=8.5); a.set_ylim(0, 3.1); a.set_xticks([0, .5, 1]); a.grid(color="#e6e6e6", lw=.5); a.set_xlabel("$u$")
ax[0].set_ylabel("$h(u)$"); save(f, "fig1")
# ---- simulation data
K = ["rep", "H", "xi", "n", "cens", "ctype"]
q = pd.read_csv(S+"misspecified_quantiles.csv.gz"); q["mod"] = q.model+q.m.replace(0, "").astype(str)
p = pd.read_csv(S+"misspecified_pot.csv.gz"); d = pd.concat([q, p[p["mod"] == "POT25"]])
O = ["gpd0", "Beta", "BetaML", "Bernstein10", "Bernstein20", "Histogram10", "Histogram20", "POT25", "Bayes"]; O0 = O[:-1]
by = pd.read_csv(S+"misspecified_bayes.csv.gz").set_index(K)                          # replications 0-199 only: other entries are NaN
NM = ["GPD", "Beta", "Beta (ML)", "Bern.\\ 10", "Bern.\\ 20", "Hist.\\ 10", "Hist.\\ 20", "POT", "Bayes"]
W = {c: d.pivot(index=K, columns="mod", values=c)[O0] for c in ("r99", "r999")}; ok = ~W["r99"].isna().any(axis=1)
for c in W: W[c]["Bayes"] = by[c+"_m"].reindex(W[c].index)
big = ok & (ok.index.get_level_values("n") >= 500)
# ---- Figure 2
f, ax = plt.subplots(1, 2, figsize=(7.4, 5.7), sharey=True); w = W["r99"][big]
sel = [("GPD", "gpd0"), ("Beta", "Beta"), ("Bernstein", "Bernstein10"), ("Histogram", "Histogram10"), ("Bayes", "Bayes"), ("POT", "POT25")]
for a, (c, t) in zip(ax, [("exp", "Exponential censoring"), ("unif", "Uniform censoring")]):
    z = w.xs(c, level="ctype")
    for i, s in enumerate(SH):
        if i % 2 == 0: a.axhspan(i-.5, i+.5, color="#f5f5f5", lw=0)
        for j, (l, m) in enumerate(sel):
            lo, me, hi = np.exp(z.xs(s, level="H")[m].quantile([.25, .5, .75])); y = i+(j-2.5)*.145
            a.plot([lo, hi], [y, y], color=C[l][0], lw=1.6); a.plot(me, y, C[l][1], color=C[l][0], ms=5.5, mec="white", mew=.8, label=l if i == 0 else None)
    a.set_xscale("log"); a.set_xlim(.08, 1e3); a.axvline(1, color="#666", lw=1, ls=(0, (6, 4)), zorder=0); a.set_title(t, fontsize=10)
    a.set_yticks(range(6), [LAB[s] for s in SH]); a.set_ylim(5.5, -.5); a.set_xlabel("Estimated / true 0.99 quantile"); a.tick_params(axis="y", length=0)
h, l = ax[0].get_legend_handles_labels(); f.legend(h, ["Bayesian Bernstein" if v == "Bayes" else v for v in l], ncol=6, columnspacing=1.2, handletextpad=.4, loc="upper center", bbox_to_anchor=(.5, 1.05), frameon=False); save(f, "fig2")
# ---- Figure 3: applications
f4, ax4 = plt.subplots(1, 3, figsize=(7.4, 2.7)); f, ax = plt.subplots(2, 3, figsize=(7.4, 4.9)); BC = np.load(S+"applications_bayes_curves.npz"); boot = pd.read_csv(S+"applications_tail_summaries.csv.gz"); boot = boot[boot.b == 0]
for j, (nm, (t, e)) in enumerate(A.DATA.items()):
    a, g = ax[0, j], ax[1, j]; T = t.max(); x = np.linspace(1e-6, 2*T, 600)
    s = np.sort(np.unique(t[e])); r = np.array([(t >= v).sum() for v in s]); k = np.array([(t[e] == v).sum() for v in s])
    km = np.cumprod(1-k/r); gw = np.cumsum(k/(r*np.maximum(r-k, 1e-9))); lg = np.log(-np.log(km)); se = np.sqrt(gw)/np.abs(np.log(km))
    xs = np.r_[0, s, T]; pad = lambda v: np.r_[1, v, v[-1]]
    a.fill_between(xs, pad(np.exp(-np.exp(lg+1.96*se))), pad(np.exp(-np.exp(lg-1.96*se))), step="post", color="#dddddd", lw=0, label="KM 95% band")
    # Figure 4: fitted survival / Kaplan-Meier, on a fine grid that includes both sides of every jump; after the longest follow-up T the Kaplan-Meier estimate is held constant
    b4 = ax4[j]; xr = np.unique(np.r_[np.linspace(1e-6, 2*T, 6001), T, s, s*(1-1e-9)]); kr = np.r_[1, km][np.searchsorted(s, xr, side="right")]
    b4.fill_between(xs, pad(np.exp(-np.exp(lg+1.96*se))/km), pad(np.exp(-np.exp(lg-1.96*se))/km), step="post", color="#dddddd", lw=0, label="KM 95% band / KM"); b4.axhline(1, color="#222", lw=.9)
    b4.set_ylim(*[(.3, 1.65), (.3, 1.65), (.5, 1.15)][j]); b4.set_xlim(0, 2*T); b4.axvline(T, color="#888", lw=.8, ls=(0, (6, 4))); b4.set_xlabel("Months"); b4.set_title(["Bladder, placebo", "Bladder, thiotepa", "Colon cancer"][j], fontsize=10)
    def ratio(l, y, c):
        b4.plot(xr, y/kr, color=C[c][0], ls=C[c][2], lw=1.4, label=l); z = y/kr; w = xr <= T; print("ratio", nm, l, "within follow-up: min %.3f max %.3f, at T %.3f" % (z[w].min(), z[w].max(), z[w][-1]), "at 1.5T %.3f, at 2T %.3f" % (np.interp(1.5*T, xr, z), z[-1]))
    a.step(xs, pad(km), where="post", color="#222", lw=.9, label="Kaplan–Meier")
    for kn in ("Beta", "Bernstein", "Histogram"):
        b = boot[(boot.data == nm) & (boot.kernel == kn)].iloc[0]; sf, KK = A.sfv(t, e, b.xi, b.sigma, kn)
        a.plot(x, np.ravel(sf(genpareto.sf(x, b.xi, scale=b.sigma))), color=C[kn][0], ls=C[kn][2], lw=1.7, label=kn)
        ratio(kn, np.ravel(sf(genpareto.sf(xr, b.xi, scale=b.sigma))), kn)
        uu = np.linspace(.001, .999, 999); g.plot(uu, np.ravel(KK.pdf(uu)), color=C[kn][0], ls=C[kn][2], lw=1.7)
        if kn == "Beta": print(nm, "kappa", KK.a)
        print(nm, kn, "S(T)", np.ravel(sf(np.array([genpareto.sf(T, b.xi, scale=b.sigma)]))), "S(2T)", np.ravel(sf(np.array([genpareto.sf(2*T, b.xi, scale=b.sigma)]))), "max |S-KM| on events", np.abs(np.ravel(sf(genpareto.sf(s, b.xi, scale=b.sigma)))-km).max().round(3))
    bx, bS, bw = (BC[f"{j}_{k}"] for k in "xSw"); from scipy.stats import beta as bd
    a.fill_between(bx, bS[1], bS[2], color=C["Bayes"][0], alpha=.13, lw=0, label="Bayesian 95% band"); a.plot(bx, bS[0], color=C["Bayes"][0], ls=C["Bayes"][2], lw=1.7, label="Bayesian Bernstein")
    ratio("Bayesian Bernstein", np.exp(np.interp(xr, np.r_[0, bx], np.r_[0, np.log(bS[0])])), "Bayes")
    g.plot(uu, sum(bw[k]*bd.pdf(uu, k+1, 10-k) for k in range(10)), color=C["Bayes"][0], ls=C["Bayes"][2], lw=1.7)
    nl = lambda v: -(np.log((1-1/(1+np.exp(-v[0])))*np.exp(v[1])*np.exp(-np.exp(v[1])*t[e])).sum()+np.log(1/(1+np.exp(-v[0]))+(1-1/(1+np.exp(-v[0])))*np.exp(-np.exp(v[1])*t[~e])).sum())
    c = min((minimize(nl, [q0, -np.log(t.mean())], method="Nelder-Mead", options=dict(maxiter=4000)) for q0 in (-2, 0, 1)), key=lambda r: r.fun).x; pi = 1/(1+np.exp(-c[0]))
    a.plot(x, pi+(1-pi)*np.exp(-np.exp(c[1])*x), color="#555555", lw=1, ls=(0, (3, 1, 1, 1, 1, 1)), label="Mixture cure"); print(nm, "cure", pi, "S(2T)", pi+(1-pi)*np.exp(-np.exp(c[1])*2*T), "KM end", km[-1])
    a.axvline(T, color="#888", lw=.8, ls=(0, (6, 4))); a.set_ylim(0, 1.02); a.set_xlim(0, 2*T); a.set_xlabel("Months"); a.set_title(["Bladder, placebo", "Bladder, thiotepa", "Colon cancer"][j], fontsize=10)
    g.set_ylim(0, 6); g.set_xlim(0, 1); g.set_xlabel("$u$")
ax[0, 0].set_ylabel("Survival probability"); ax[1, 0].set_ylabel("$\\hat h(u)$"); f.tight_layout()
h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.09), frameon=False, fontsize=8.5, columnspacing=1.2, handlelength=2.2); save(f, "fig3")
ax4[0].set_ylabel("Fitted survival / Kaplan–Meier"); f4.tight_layout(); h, l = ax4[0].get_legend_handles_labels(); f4.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.08), frameon=False, fontsize=8.5, columnspacing=1.2, handlelength=2.2); save(f4, "fig4")
# ---- tables
def num(v, fmt):
    if abs(v) >= 1e5: e = int(np.floor(np.log10(abs(v)))); return f"${v/10**e:.0f}{{\\cdot}}10^{{{e}}}$" if round(v/10**e) < 10 else f"$10^{{{e+1}}}$"
    z = f"{v:,.0f}".replace(",", "{,}") if abs(v) >= 100 else fmt.format(v)
    return z.replace("-0.00", "0.00").replace("-", "$-$")
def tex(df, idx, cap, lab, fmt="{:.2f}", cols=NM, long=False, note=None):
    n = len(idx); o = []
    hd = " & ".join(idx+list(cols))+" \\\\ \\midrule"; al = "l"*n+"r"*len(cols)
    if long: o += [f"\\begin{{longtable}}{{{al}}}", f"\\caption{{{cap}}}\\label{{{lab}}}\\\\ \\toprule", hd, "\\endfirsthead \\toprule", hd, "\\endhead \\bottomrule \\endfoot"]
    else: o += ["\\begin{table}[!htb]\\centering\\small\\setlength{\\tabcolsep}{2.5pt}", f"\\caption{{{cap}}}\\label{{{lab}}}", f"\\begin{{tabular}}{{{al}}} \\toprule", hd]
    prev = None
    for i, r in df.iterrows():
        i = i if isinstance(i, tuple) else (i,)
        if prev is not None and i[0] != prev: o.append("\\addlinespace")
        first = i[0] != prev or long; prev = i[0]
        nm = lambda v: {"exp": "Exp.", "unif": "Unif."}.get(v, LAB.get(v, f"{v:g}" if isinstance(v, (int, float, np.number)) else v))
        o.append(" & ".join(([nm(i[0])] if first else [""])+[nm(v) for v in i[1:]]+[num(v, fmt) for v in r])+" \\\\")
    o += ["\\bottomrule\\end{longtable}"] if False else (["\\end{longtable}"] if long else ["\\bottomrule\\end{tabular}", "\\end{table}"])
    open(f"tabs/{lab.split(':')[1]}.tex", "w").write("\n".join(o))
def order(t):
    if "H" in t.index.names:
        t = t.reset_index(); ix = [c for c in t.columns if c in K]; t["H"] = pd.Categorical(t.H, SH, ordered=True); t = t.sort_values(ix); t["H"] = t.H.astype(str); t = t.set_index(ix)
    return t
E = lambda w, by: order(np.exp(w.abs().groupby(by).median())); M = lambda w, by: order(np.exp(w.groupby(by).median()))
F = pd.read_csv(S+"misspecified_fits.csv.gz"); F["mod"] = F.model+F.m.replace(0, "").astype(str); F["e"] = F.xi_hat-F.xi
Px = p[p["mod"] == "POT25"].copy(); Px["e"] = Px.xi_hat-Px.xi
X = pd.concat([F, Px]).pivot(index=K, columns="mod", values="e")[O0]; X["Bayes"] = (by.xi_m-by.index.get_level_values("xi")).reindex(X.index)
mc = ["gpd0", "Beta", "Bernstein10", "Histogram10", "Bayes", "POT25"]; mn = ["GPD", "Beta", "Bernstein", "Histogram", "Bayes", "POT"]
xb = X[big]
tex(order(xb.groupby(["ctype", "xi", "H"]).median())[mc], ["Cens.", "$\\xi$", "$H$"], "Median error of $\\hat\\xi$ ($\\hat\\xi-\\xi$), pooled over $n\\in\\{500,1000\\}$ and both censoring proportions. Bernstein, histogram and Bayesian fits with $m=10$", "tab:xi", cols=mn)
def comb(w):
    a, b = M(w, ["ctype", "H"])[mc], E(w, ["ctype", "H"])[mc]
    return a.join(b, rsuffix="_e")
def tex2(w, cap, lab):
    t = comb(w); o = ["\\begin{table}[!htb]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.2pt}", f"\\caption{{{cap}}}\\label{{{lab}}}", "\\begin{tabular}{llrrrrrrcrrrrrr} \\toprule",
      " & & \\multicolumn{6}{c}{Median ratio} & & \\multicolumn{6}{c}{Typical error factor}\\\\ \\cmidrule{3-8}\\cmidrule{10-15}",
      "Cens. & $H$ & GPD & Beta & Bern. & Hist. & Bayes & POT & & GPD & Beta & Bern. & Hist. & Bayes & POT\\\\ \\midrule"]
    fm = lambda v: f"{v:,.0f}".replace(",", "{,}") if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}"); pr = None
    for (c, h), r in t.iterrows():
        if pr and c != pr: o.append("\\addlinespace")
        o.append(({"exp": "Exp.", "unif": "Unif."}[c] if c != pr else "")+f" & {LAB[h]} & "+" & ".join(fm(v) for v in r[:6])+" & & "+" & ".join(fm(v) for v in r[6:])+" \\\\"); pr = c
    o += ["\\bottomrule\\end{tabular}", "\\end{table}"]; open(f"tabs/{lab.split(':')[1]}.tex", "w").write("\n".join(o))
D = " Median of estimated/true quantile and typical error factor, $\\exp\\{\\mathrm{median}\\,|\\log(\\hat q_p/q_p)|\\}$, pooled over $\\xi$, $n\\in\\{500,1000\\}$ and both censoring proportions; 1 is ideal in both. Bern., Hist.\\ and Bayes with $m=10$"
tex2(W["r99"][big], "Estimation of the $0.99$ quantile."+D, "tab:q99"); tex2(W["r999"][big], "Estimation of the $0.999$ quantile."+D, "tab:q999")
tex(E(W["r99"][ok], ["ctype", "cens", "n"])[mc], ["Cens.", "Prop.", "$n$"], "Typical error factor for the $0.99$ quantile by sample size and censoring, pooled over $\\xi$ and the six perturbations", "tab:byn", cols=mn)
F["cv"] = 100*F.converged.astype(str).str.lower().eq("true")
cv = F.pivot_table(index=["ctype", "cens", "n"], columns="mod", values="cv")[["Beta", "Bernstein10", "Bernstein20", "Histogram10", "Histogram20"]]
tex(cv, ["Cens.", "Prop.", "$n$"], "Percentage of fits in which the iterative procedure converged within 101 iterations", "tab:conv", fmt="{:.1f}", cols=["Beta", "Bern.\\ 10", "Bern.\\ 20", "Hist.\\ 10", "Hist.\\ 20"])
al = ["H", "ctype", "cens", "xi", "n"]; hd = ["$H$", "Cens.", "Prop.", "$\\xi$", "$n$"]
tex(order(X[ok].reset_index().groupby(al)[O].median()).reset_index().set_index(al), hd, "Median error of $\\hat\\xi$ in every scenario", "tab:sxi", long=True)
for c, nmq in (("r99", "0.99"), ("r999", "0.999")):
    z = W[c][ok].reset_index(); g = z.groupby(al)[O].median(); tex(order(np.exp(g)).reset_index().set_index(al), hd, f"Median ratio of estimated to true ${nmq}$ quantile in every scenario", f"tab:s{c}m", long=True)
    z[O] = z[O].abs(); tex(order(np.exp(z.groupby(al)[O].median())).reset_index().set_index(al), hd, f"Typical error factor for the ${nmq}$ quantile in every scenario", f"tab:s{c}e", long=True)
# ---- Bayesian intervals: coverage and width
xv = by.index.get_level_values("xi"); cv = pd.DataFrame({"xi": (by.xi_l < xv) & (xv < by.xi_u), "r99": (by.r99_l < 0) & (by.r99_u > 0), "r999": (by.r999_l < 0) & (by.r999_u > 0), "S": (by.S2_l <= by.Strue_2max) & (by.Strue_2max <= by.S2_u)})*100.
cv["w99"] = np.exp(by.r99_u-by.r99_l); g = cv.groupby(["ctype", "H", "n"]); t = g[["xi", "r99", "r999", "S"]].mean(); t["w99"] = g.w99.median(); pass
o = ["\\begin{table}[!htb]\\centering\\small\\setlength{\\tabcolsep}{4pt}", "\\caption{Bayesian Bernstein fit: coverage (\\%) of the 95\\% posterior intervals for the $0.99$ and $0.999$ quantiles, and median ratio of the upper to the lower limit of the interval for the $0.99$ quantile, over both values of $\\xi$ and both censoring proportions (800 samples per entry)}\\label{tab:cover}",
     "\\begin{tabular}{llrrrcrrrcrrr} \\toprule", " & & \\multicolumn{3}{c}{Coverage, $q_{0.99}$} & & \\multicolumn{3}{c}{Coverage, $q_{0.999}$} & & \\multicolumn{3}{c}{Upper/lower, $q_{0.99}$}\\\\ \\cmidrule{3-5}\\cmidrule{7-9}\\cmidrule{11-13}", "Cens. & $H$ & 100 & 500 & 1000 & & 100 & 500 & 1000 & & 100 & 500 & 1000\\\\ \\midrule"]; pr = None
for c in ("exp", "unif"):
    if pr: o.append("\\addlinespace")
    for h in SH:
        r = {k: [t.loc[(c, h, n), k] for n in (100, 500, 1000)] for k in ("r99", "r999", "w99")}; o.append(({"exp": "Exp.", "unif": "Unif."}[c] if c != pr else "")+f" & {LAB[h]} & "+" & & ".join(" & ".join(fmt % v for v in r[k]) for k, fmt in (("r99", "%.0f"), ("r999", "%.0f"), ("w99", "%.0f")))+" \\\\"); pr = c
o += ["\\bottomrule\\end{tabular}", "\\end{table}"]; open("tabs/cover.tex", "w").write("\n".join(o)); print("\n".join(o))
t = g[["xi", "S"]].mean().round(1); print(t.unstack("n"))
# effect of using 200 replications for the Bayesian fit only: the other methods on the same 200
z = W["r99"][big]; a, b = E(z, ["ctype", "H"]), E(z[z.index.get_level_values("rep") < 200], ["ctype", "H"]); print("EF, 200 against 500 reps: ratio\n", (b/a).round(3).to_string())
# ---- Monte Carlo error of the pooled medians (resampling replications)
rng = np.random.default_rng(1); ar = {}
for c in ("exp", "unif"):
    for s in SH:
        z = W["r99"][big].xs((c, s), level=("ctype", "H"))[mc]; rp = z.index.get_level_values("rep").to_numpy(); ix = [np.flatnonzero(rp == r) for r in range(500)]; v = z.to_numpy()
        b = [(lambda k: np.r_[np.nanmedian(v[k], 0), np.nanmedian(np.abs(v[k]), 0)])(np.concatenate([ix[r] for r in rng.integers(0, 500, 500)])) for _ in range(100)]; ar[c, s] = np.std(b, 0)
m = pd.DataFrame(ar, index=[x+y for y in ("_ratio", "_err") for x in mc]).T; print("MC SE on log scale\n", m.round(3).to_string())
print(open("tabs/xi.tex").read())
