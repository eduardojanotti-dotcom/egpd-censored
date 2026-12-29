"""Same Bernstein model (m=10) estimated in three ways on the same samples (n=500, replications 0-49); writes tabs/sml.tex"""
from bayes_tables import *
import sys
a=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else RES+'misspecified_bernstein_ml.csv.gz').set_index(K);w=r['r99'].loc[a.index,['Bernstein10','Bayes']].copy();w.insert(1,'ML',a.ml_r99)
SH=["identity","power3","earlyhump","latehump","bimodal","powermix"];LAB=dict(zip(SH,["Identity","Cubic","Early hump","Late hump","Bimodal","Power mixture"]))
g=w.groupby(['ctype','H']);A=np.exp(g.median());E=np.exp(w.abs().groupby(['ctype','H']).median());I=np.exp(g.quantile(.75)-g.quantile(.25))
f_=lambda v:f"{v:.2f}" if v<10 else(f"{v:.1f}" if v<100 else("$>$1{,}000" if v>1000 else f"{v:.0f}"))
L=[r"\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}",r"\caption{Bernstein model with $m=10$ estimated by the iterative algorithm (Iter.), by direct maximum likelihood (ML) and by the Bayesian fit with $\xi\sim N(0,1)$ (Bayes), for the $0.99$ quantile with $n=500$: median ratio of the estimate to the true quantile, ratio of the upper to the lower quartile of the estimates divided by the true quantile, and typical error factor. The three methods were applied to the same 200 samples per row, pooled over $\xi$ and the censoring proportions}\label{tab:sml}",r"\begin{tabular}{llrrrcrrrcrrr} \toprule",r" & & \multicolumn{3}{c}{Median ratio} & & \multicolumn{3}{c}{Quartile ratio} & & \multicolumn{3}{c}{Error factor}\\ \cmidrule{3-5}\cmidrule{7-9}\cmidrule{11-13}",r"Cens. & $H$ & Iter. & ML & Bayes & & Iter. & ML & Bayes & & Iter. & ML & Bayes\\ \midrule"];pr=None
for c in('exp','unif'):
    if pr:L.append(r"\addlinespace")
    for h in SH:L.append(({'exp':'Exp.','unif':'Unif.'}[c] if c!=pr else '')+f" & {LAB[h]} & "+" & & ".join(" & ".join(f_(v) for v in T.loc[(c,h)]) for T in(A,I,E))+r" \\");pr=c
os.makedirs('tabs',exist_ok=True);open('tabs/sml.tex','w').write("\n".join(L+[r"\bottomrule\end{tabular}",r"\end{table}"]));print("\n".join(L));print('overall EF',ef(w,['ctype']))
