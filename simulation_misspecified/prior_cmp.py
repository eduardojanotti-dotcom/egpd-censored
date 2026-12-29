"""Prior sensitivity: xi ~ N(0,3^2) against N(0,1) on the same samples (n=500, replications 0-49); writes tabs/sprior.tex"""
from bayes_tables import *
import sys
a=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else RES+'misspecified_bayes_sd3.csv.gz').set_index(K);b1=b.loc[a.index]
print(len(a),'rhat>1.05: N(0,9)',(a.rhat>1.05).mean(),'N(0,1)',(b1.rhat>1.05).mean())
o=[]
for z in(b1,a):
    g=lambda s:s.groupby(['ctype','H'])
    o.append(pd.DataFrame({'ratio':np.exp(g(z.r99_m).median()),'EF':np.exp(g(z.r99_m.abs()).median()),'cov':100*g((z.r99_l<0)&(z.r99_u>0)).mean(),'width':np.exp(g(z.r99_u-z.r99_l).median())}))
t=pd.concat(o,axis=1,keys=['N1','N3']);print(t.round(2));print('median ratio of widths',np.exp(((a.r99_u-a.r99_l)-(b1.r99_u-b1.r99_l)).groupby(['ctype','H']).median()).round(1).to_dict())
SH=["identity","power3","earlyhump","latehump","bimodal","powermix"];LAB=dict(zip(SH,["Identity","Cubic","Early hump","Late hump","Bimodal","Power mixture"]));L=[];pr=None
L=[r"\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}",r"\caption{Sensitivity of the Bayesian Bernstein fit to the prior on $\xi$, for the $0.99$ quantile with $n=500$: median ratio of the posterior median to the true quantile, typical error factor (EF), coverage (\%) of the 95\% intervals, and median ratio of their upper to lower limits. Both priors were applied to the same 200 samples per row, pooled over $\xi$ and the censoring proportions}\label{tab:sprior}",r"\begin{tabular}{llrrrrcrrrr} \toprule",r" & & \multicolumn{4}{c}{$\xi\sim N(0,1)$} & & \multicolumn{4}{c}{$\xi\sim N(0,3^2)$}\\ \cmidrule{3-6}\cmidrule{8-11}",r"Cens. & $H$ & Ratio & EF & Cov. & Up./low. & & Ratio & EF & Cov. & Up./low.\\ \midrule"]
for c in('exp','unif'):
    if pr:L.append(r"\addlinespace")
    for h in SH:
        r_=t.loc[(c,h)];f_=lambda k:f"{r_[k,'ratio']:.2f} & {r_[k,'EF']:.2f} & {r_[k,'cov']:.0f} & {r_[k,'width']:.0f}";L.append(({'exp':'Exp.','unif':'Unif.'}[c] if c!=pr else '')+f" & {LAB[h]} & {f_('N1')} & & {f_('N3')} \\\\");pr=c
os.makedirs('tabs',exist_ok=True);open('tabs/sprior.tex','w').write("\n".join(L+[r"\bottomrule\end{tabular}",r"\end{table}"]))
