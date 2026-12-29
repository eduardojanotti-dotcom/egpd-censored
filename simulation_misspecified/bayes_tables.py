"""Bayesian Bernstein against the other methods on the same samples, by n, xi and censoring."""
import os; RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', '')
import pandas as pd,numpy as np
pd.set_option("display.width",220,"display.max_columns",40,"display.max_rows",200)
K=["rep","H","xi","n","cens","ctype"];o=['Beta','Bernstein10','Histogram10','POT25']
b=pd.read_csv(RES+'misspecified_bayes.csv.gz').set_index(K)
q=pd.read_csv(RES+'misspecified_quantiles.csv.gz');q['mod']=q.model+q.m.replace(0,'').astype(str)
p=pd.read_csv(RES+'misspecified_pot.csv.gz');p=p[p['mod']=='POT25']
f=pd.read_csv(RES+'misspecified_fits.csv.gz');f['mod']=f.model+f.m.replace(0,'').astype(str)
r={}
for c in('r95','r99','r999'):
    w=pd.concat([q,p]).pivot(index=K,columns='mod',values=c)[o].reindex(b.index);w.insert(0,'Bayes',b[c+'_m']);r[c]=w
ef=lambda w,by:np.exp(w.dropna().abs().groupby(by).median()).round(2)
if __name__=='__main__':
    print('NaN by method',r['r99'].isna().sum().to_dict(),r['r99'].isna().groupby('n').POT25.mean().to_dict())
    for c in r:
        print(c,'EF by n\n',ef(r[c],['ctype','n','H']))
    w=r['r99'];w=w[w.index.get_level_values('n')>=500]
    print('n>=500 r99 ratio\n',np.exp(w.dropna().groupby(['ctype','H']).median()).round(2),'\nEF\n',ef(w,['ctype','H']),'\nEF by xi\n',ef(w,['ctype','xi']),'\nEF by cens\n',ef(w,['ctype','cens']))
    be=f.pivot(index=K,columns='mod',values='bulk_err')[o[:3]].reindex(b.index);be.insert(0,'Bayes',b.bulk_err)
    print('median 100*bulk error\n',(100*be.groupby(['ctype','n','H']).median()).round(2))
    e=f.pivot(index=K,columns='mod',values='xi_hat')[o[:3]].reindex(b.index);e.insert(0,'Bayes',b.xi_m);e=e.sub(e.index.get_level_values('xi'),axis=0)
    e=e[e.index.get_level_values('n')>=500]
    print('xi bias(median), RMSE n>=500\n',e.groupby(['ctype','H']).median().round(2),'\n',np.sqrt((e**2).groupby(['ctype','H']).mean()).round(2))
    x=b.index.get_level_values('xi');S=b.Strue_2max
    cv=pd.DataFrame({'xi':(b.xi_l<x)&(x<b.xi_u),**{c:(b[c+'_l']<0)&(b[c+'_u']>0) for c in r},'S2':(b.S2_l<=S)&(S<=b.S2_u)});print('coverage by n\n',cv.groupby(['ctype','n','H']).mean().round(3))
    g=pd.Series(np.exp(b.r99_u-b.r99_l),b.index);print('upper/lower q99\n',g.groupby(['ctype','n','H']).median().round(1).unstack('H'))
    # paired: share of samples where Bayes is closer to the true q99
    for m in o:
        z=w[['Bayes',m]].dropna().abs();print('Bayes closer than',m,(z.Bayes<z[m]).groupby(['ctype','H']).mean().round(2).to_dict())
    print('rhat>1.05: drop effect',(b.rhat>1.05).sum());ok=b.rhat<=1.05;print(ef(r['r99'][ok],['ctype','H']).Bayes.to_dict())
