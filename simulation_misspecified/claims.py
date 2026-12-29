"""Numbers quoted in the text about the iterative, direct ML and POT fits."""
import os; RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', '')
import pandas as pd,numpy as np
pd.set_option("display.width",200,"display.max_columns",30)
K=["rep","H","xi","n","cens","ctype"]
f=pd.read_csv(RES+'misspecified_fits.csv.gz');f['mod']=f.model+f.m.replace(0,'').astype(str)
q=pd.read_csv(RES+'misspecified_quantiles.csv.gz');q['mod']=q.model+q.m.replace(0,'').astype(str)
p=pd.read_csv(RES+'misspecified_pot.csv.gz');p=p[p['mod']=='POT25']
print('secs per fit: median / mean / p99\n',f.groupby(['n','mod']).secs.describe(percentiles=[.5,.99])[['50%','mean','99%']].unstack(0).round(4))
print('iters\n',f.groupby(['mod']).iters.describe()[['mean','50%','75%','max']].round(1))
print('events',f.groupby(['ctype','cens']).events.mean())
E=q.pivot(index=K,columns='mod',values='r99').abs();E['POT25']=p.set_index(K).r99.abs()
B=f.pivot(index=K,columns='mod',values='bulk_err')
M=['Beta','Bernstein10','Histogram10'];ok=E[M].notna().all(axis=1)&(E.index.get_level_values('n')>=500);e=E[ok];b=B.loc[e.index]
best=b[M].idxmin(axis=1);tb=e[M].idxmin(axis=1)
print('model w/ smallest bulk err also smallest q99 err %',(best==tb).groupby(['ctype','H']).mean().mul(100).round(1).unstack(0),(best==tb).mean())
print('share chosen by bulk',best.groupby(level='H').value_counts(normalize=True).unstack().round(2)); print('share best tail',tb.groupby(level='H').value_counts(normalize=True).unstack().round(2))
sel=pd.Series(e[M].to_numpy()[np.arange(len(e)),b[M].to_numpy().argmin(1)],e.index)
print('err factor oracle-bulk-selected vs Beta',np.exp(sel.groupby(['ctype','H']).median()).round(2).unstack(0))
from scipy.stats import spearmanr
print('spearman bulk err vs tail err within scenario (median over scen)');
for m in M+['gpd0']:
    r=[spearmanr(b.loc[g.index,m],g[m]).statistic for _,g in e.groupby(['H','xi','n','cens','ctype'])];print(m,np.round([np.median(r),min(r),max(r)],2))
# disagreement Beta vs POT as a warning
qq=q[q['mod']=='Beta'].set_index(K).r99;pp=p.set_index(K).r99
d=(qq-pp).dropna();d=d[np.isfinite(d)];x=pd.DataFrame({'d':d.abs(),'b':qq.loc[d.index].abs(),'p':pp.loc[d.index].abs(),'s':d}).reset_index()
x['g']=pd.cut(np.exp(x.d),[0,1.25,1.5,2,3,1e9])
for nm,z in [('all n',x),('n>=500',x[x.n>=500])]:
    for c in ['exp','unif']:
        g=z[z.ctype==c].groupby('g',observed=True);print(nm,c,'\n',pd.DataFrame({'share':g.size()/len(z[z.ctype==c]),'errBeta':np.exp(g.b.median()),'errPOT':np.exp(g.p.median()),'Beta>2x off':g.b.apply(lambda v:(v>np.log(2)).mean()),'bothGood1.5':g.apply(lambda v:((v.b<np.log(1.5))).mean())}).round(2))
z=x[x.n>=500];print('median disagreement factor by H\n',np.exp(z.groupby(['ctype','H']).d.median()).round(2).unstack(0)); print('spearman d vs beta err',z.groupby('ctype').apply(lambda v:spearmanr(v.d,v.b).statistic))
mis=~z.H.isin(['identity','power3']);print('P(d>2) well-spec vs misspec',z.groupby([mis.rename('mis'),'ctype']).d.apply(lambda v:(v>np.log(2)).mean()).round(2))
