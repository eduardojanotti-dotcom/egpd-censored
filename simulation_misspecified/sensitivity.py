"""Same sample, different fitted perturbation: largest/smallest estimate among the iterative Beta, Bernstein and histogram fits (m=10)."""
from bayes_tables import *
M=['Beta','Bernstein10','Histogram10']
W={c:pd.concat([q]).pivot(index=K,columns='mod',values=c)[M].dropna() for c in('q95','q99','q999')}
s={c:np.log(w.max(axis=1)/w.min(axis=1)) for c,w in W.items()}
be=f.pivot(index=K,columns='mod',values='bulk_err')[M].reindex(W['q99'].index)
D=pd.DataFrame(s);D['bulk_max']=be.max(axis=1);D['ctype_']=0
g=lambda by,z=D:np.exp(z.groupby(by)[['q95','q99','q999']].median()).round(2).assign(bulk=z.groupby(by).bulk_max.median().round(4),over2=(z.q99>np.log(2)).groupby([z.index.get_level_values(k) for k in ([by] if isinstance(by,str) else by)]).mean().round(3),over10=(z.q99>np.log(10)).groupby([z.index.get_level_values(k) for k in ([by] if isinstance(by,str) else by)]).mean().round(3))
B=D[D.index.get_level_values('n')>=500]
print(g(['ctype','H'],B));print(g(['ctype','cens','n']));print(g(['ctype'],B));print('all n>=500',np.exp(B[['q95','q99','q999']].median()).round(2).to_dict(),(B.q99>np.log(2)).mean())
# only samples where all three fits are close to the truth during follow-up
c=B[B.bulk_max<.02];print('all three bulk errors < 0.02: share',len(c)/len(B));print(g(['ctype'],c))
c=B[B.bulk_max<.015];print('< 0.015: share',len(c)/len(B));print(g(['ctype'],c))
# without the samples in which one of the three fits did not converge, and for the Beta and histogram fits only
cv=f.pivot(index=K,columns='mod',values='converged')[M].astype(str).apply(lambda x:x.str.lower().eq('true')).all(axis=1).reindex(B.index)
c=B[cv];print('all three converged: share',cv.groupby('ctype').mean().round(2).to_dict());print(g(['ctype'],c))
w=np.log(W['q99']);d=(w.Beta-w.Histogram10).abs();d=d[d.index.get_level_values('n')>=500];print('Beta/histogram only, q99',np.exp(d.groupby('ctype').median()).round(2).to_dict())
