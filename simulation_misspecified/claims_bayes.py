"""Numbers quoted in the text about the Bayesian fit."""
from bayes_tables import *
b['S']=(b.S2_l<=b.Strue_2max)&(b.Strue_2max<=b.S2_u)
print(b.groupby('n').secs.median(),b.secs.median(),'longer',b.longer.mean(),'rhat>1.05',(b.rhat>1.05).mean(), 'excluding power mixture',(b.drop('powermix',level='H').rhat>1.05).mean())
z=r['r99'].dropna().copy();be=f.pivot(index=K,columns='mod',values='bulk_err')[o[:3]].reindex(z.index);be.insert(0,'Bayes',b.bulk_err)
z=z[z.index.get_level_values('n')>=500];be=be.loc[z.index];M=['Bayes']+o[:3];a=z[M].abs()
print('4 models: bulk-best is tail-best',(be[M].idxmin(axis=1)==a.idxmin(axis=1)).mean())
sel=pd.Series(a.to_numpy()[np.arange(len(a)),be[M].to_numpy().argmin(1)],a.index);print('EF selected by bulk\n',np.exp(sel.groupby(['ctype','H']).median()).round(2).unstack(0))
print('MAE xi 50% unif by n',(b.xi_m-b.index.get_level_values('xi')).abs().xs((.5,'unif'),level=('cens','ctype')).groupby('n').median())
for m in o:print('EF overall vs',m,ef(z[['Bayes',m]],['ctype']).to_dict())
# spread of the bias/variance: interquartile factor of est/true
print('IQR factor q99',np.exp(z.groupby(['ctype','H']).quantile(.75)-z.groupby(['ctype','H']).quantile(.25)).round(2))
w=r['r999'].dropna().abs();w=w[w.index.get_level_values('n')>=500];print('within 1.5, q999',(w<np.log(1.5)).groupby(['ctype','H']).mean().round(2))
print('coverage by prior-relevant xi',pd.DataFrame({'c':(b.r99_l<0)&(b.r99_u>0)}).groupby(['xi','H']).mean().unstack(0).round(3))
