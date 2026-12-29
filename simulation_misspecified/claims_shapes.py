"""Further numbers quoted in the text, and the distance of each true perturbation to the Bernstein family."""
from bayes_tables import *
from scipy.stats import beta
from scipy.optimize import minimize
Z=pd.concat([q,p]).pivot(index=K,columns='mod',values='r99')
fx=f.pivot(index=K,columns='mod',values='xi_hat');fx['Bayes']=b.xi_m;e=fx.sub(fx.index.get_level_values('xi'),axis=0).abs()
print('MAE xi unif 50%\n',e.xs((.5,'unif'),level=('cens','ctype')).groupby('n').median().round(2)[['Beta','Bernstein10','Histogram10','Bayes']])
print('samples',len(Z),'failed fits',Z.isna().sum().to_dict());print('POT excluded % n=100',Z.POT25.isna().groupby(['n','cens','ctype']).mean().mul(100).round(2).to_dict())
w=Z[Z.index.get_level_values('n')>=500]
print('BetaML against Beta, q99 ratio and EF\n',np.exp(w[['Beta','BetaML']].groupby(['ctype','H']).median()).round(2),'\n',np.exp(w[['Beta','BetaML','Bernstein20','Histogram20']].abs().groupby(['ctype','H']).median()).round(2))
d=(w.Beta-w.POT25).dropna().abs();print('P(Beta and POT differ >2) by H\n',(d>np.log(2)).groupby(['ctype','H']).mean().round(2).unstack(0));print('>3\n',(d>np.log(3)).groupby(['ctype','H']).mean().round(2).unstack(0))
x=pd.DataFrame({'d':d,'b':w.Beta.abs().loc[d.index]});x['g']=pd.cut(np.exp(x.d),[0,1.25,3,1e99])
print('EF of Beta by agreement, without bimodal',np.exp(x.drop('bimodal',level='H').groupby(['ctype','g'],observed=True).b.median()).round(2).to_dict())
a=pd.read_csv(RES+'misspecified_bernstein_ml.csv.gz').set_index(K);z=pd.DataFrame({'ml':a.ml_r99.abs(),'by':b.r99_m.loc[a.index].abs()});print('Bayes closer than ML\n',(z.by<z.ml).groupby(['ctype','H']).mean().round(2).unstack(0))
be=f.pivot(index=K,columns='mod',values='bulk_err');be['Bayes']=b.bulk_err;print('bulk err n>=500\n',be[be.index.get_level_values('n')>=500].groupby(['ctype','H']).median().round(4)[['gpd0','Beta','Bernstein10','Histogram10','Bayes']])
print('xi coverage bimodal',((b.xi_l<b.index.get_level_values('xi'))&(b.index.get_level_values('xi')<b.xi_u)).xs('bimodal',level='H').groupby(['ctype','n']).mean().round(3).to_dict())
# how well can ten Bernstein components represent each true density? (KL projection with theta known)
u=(np.arange(20000)+.5)/20000;B=np.array([beta.pdf(u,k,11-k) for k in range(1,11)])
hd={"identity":1+0*u,"power3":3*u**2,"earlyhump":.5+.5*beta.pdf(u,2,5),"latehump":.5+.5*beta.pdf(u,5,2),"bimodal":(1+beta.pdf(u,3,10)+beta.pdf(u,10,3))/3,"powermix":.25*u**-.5+2.5*u**4}
for s,h in hd.items():
    om=np.full(10,.1);h=h/h.mean()
    for _ in range(20000):om=om*(B@(h/(om@B)))/len(u)
    g=om@B;print(f"{s:10s} KL {np.mean(h*np.log(h/g)):.6f} max|H-Hm| {np.abs(np.cumsum(h-g)).max()/len(u):.5f} h(1) true {h[-1]:.3f} approx {10*om[-1]:.3f}")
