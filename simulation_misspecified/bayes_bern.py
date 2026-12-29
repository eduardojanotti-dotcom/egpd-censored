"""Bayesian EGPD: Bernstein perturbation with omega ~ Dirichlet(1,...,1), joint posterior of (sigma, xi, omega)
under right censoring. Priors: xi ~ N(0,1), log sigma ~ N(l0, 2^2), l0 = log(total time / events).
Sampler: Gibbs for omega (component labels), Metropolis for theta, and adaptive Metropolis on all parameters
(adaptation only during warm-up)."""
import numpy as np
from math import lgamma
from numba import njit
def binoms(m): return np.array([np.exp(lgamma(m+1)-lgamma(j+1)-lgamma(m-j+1)) for j in range(m+1)])
@njit(cache=True)
def basis(ls, xi, t, d, C, B):
    """B[i,k]: density (event) or survival (censored) of component k at G(t_i); returns sum of log g, or -inf"""
    s = np.exp(ls); m = B.shape[1]; a = 0.0; pz = np.empty(m+1); pv = np.empty(m+1)
    for i in range(len(t)):
        y = xi*t[i]/s
        if 1+y <= 0: return -np.inf
        l = -t[i]/s if abs(xi) < 1e-9 else -np.log1p(y)/xi
        v = np.exp(l); z = -np.expm1(l); pz[0] = pv[0] = 1.0
        for j in range(m): pz[j+1] = pz[j]*z; pv[j+1] = pv[j]*v
        if d[i]:
            a += (1+xi)*l-ls
            for k in range(m): B[i, k] = (k+1)*C[k+1]*pz[k]*pv[m-1-k]
        else:
            c = 0.0
            for k in range(m): c += C[k]*pz[k]*pv[m-k]; B[i, k] = c
    return a
@njit(cache=True)
def loglik(B, w):
    r = 0.0
    for i in range(B.shape[0]):
        q = 0.0
        for k in range(B.shape[1]): q += w[k]*B[i, k]
        if not q > 0: return -np.inf
        r += np.log(q)
    return r
@njit(cache=True)
def run(t, d, C, l0, x0, warm, keep, thin, seed, psd):
    np.random.seed(seed); m = len(C)-1; D = m+1; n = len(t)
    B = np.empty((n, m)); B2 = np.empty((n, m)); w = np.full(m, 1/m); ls, xi = l0+np.random.normal()*.3, x0+np.random.normal()*.2
    a = basis(ls, xi, t, d, C, B)
    while not np.isfinite(a): xi = abs(xi)+.1; a = basis(ls, xi, t, d, C, B)
    L = a+loglik(B, w); pr = lambda l, x: -.5*((l-l0)/2)**2-.5*(x/psd)**2
    out = np.empty((keep, m+2)); s1 = np.log(.1); s2 = np.log(2.38/np.sqrt(D)); mu = np.zeros(D); S = np.eye(D)*.01; Lc = np.linalg.cholesky(S); cnt = np.empty(m)
    mt = np.zeros(2); St = np.eye(2)*.05; Lt = np.linalg.cholesky(St); x = np.empty(D); acc = 0
    for it in range(warm+keep*thin):
        cnt[:] = 1.0                                                       # Gibbs: labels, then omega
        for i in range(n):
            q = 0.0
            for k in range(m): q += w[k]*B[i, k]
            r = np.random.random()*q; c = 0.0; j = m-1
            for k in range(m):
                c += w[k]*B[i, k]
                if r <= c: j = k; break
            cnt[j] += 1
        for k in range(m): w[k] = max(np.random.gamma(cnt[k], 1.0), 1e-300)
        w /= w.sum(); L = a+loglik(B, w)
        e = Lt@np.random.normal(0, 1, 2)*np.exp(s1)*5                       # theta | omega
        a2 = basis(ls+e[0], xi+e[1], t, d, C, B2); L2 = a2+loglik(B2, w) if np.isfinite(a2) else -np.inf
        p = np.exp(min(0., L2+pr(ls+e[0], xi+e[1])-L-pr(ls, xi)))
        if np.random.random() < p: ls += e[0]; xi += e[1]; a = a2; L = L2; B, B2 = B2, B
        g = min(.5, 5/(it+10)**.6)
        if it < warm: s1 += g*(p-.35)
        x[0], x[1] = ls, xi                                                 # joint move
        for k in range(m-1): x[k+2] = np.log(w[k]/w[m-1])
        y = x+Lc@np.random.normal(0, 1, D)*np.exp(s2); mx = max(0., y[2:].max()); w2 = np.empty(m)
        for k in range(m-1): w2[k] = np.exp(y[k+2]-mx)
        w2[m-1] = np.exp(-mx); w2 /= w2.sum(); ok = w2.min() > 1e-300; L2 = -np.inf
        if ok:
            a2 = basis(y[0], y[1], t, d, C, B2)
            if np.isfinite(a2): L2 = a2+loglik(B2, w2)
        p = np.exp(min(0., L2+pr(y[0], y[1])+np.log(w2).sum()-L-pr(ls, xi)-np.log(w).sum())) if ok else 0.
        if np.random.random() < p: ls, xi = y[0], y[1]; w = w2; a = a2; L = L2; B, B2 = B2, B; x[:] = y; acc += it >= warm
        if it < warm:
            s2 += g*(p-.234); h = 1/(it+2)**.7; dx = x-mu; mu += h*dx; S = (1-h)*S+h*np.outer(dx, dx)
            if it % 50 == 49: Lc = np.linalg.cholesky(S+1e-6*np.eye(D)); Lt = np.linalg.cholesky(S[:2, :2].copy()+1e-6*np.eye(2))
        elif (it-warm) % thin == thin-1:
            o = (it-warm)//thin; out[o, 0] = ls; out[o, 1] = xi; out[o, 2:] = w
    return out, acc/(keep*thin)
@njit(cache=True)
def quant(dr, C, P):
    """log quantiles for each posterior draw (bisection on log v)"""
    m = len(C)-1; R = np.empty((len(dr), len(P)))
    for r in range(len(dr)):
        w = dr[r, 2:]; ls, xi = dr[r, 0], dr[r, 1]
        for q in range(len(P)):
            lo, hi = -400.0, 0.0
            for _ in range(60):
                md = (lo+hi)/2; v = np.exp(md); s = 0.0; c = 0.0
                for k in range(m-1, -1, -1): pass
                for j in range(m, 0, -1): c += C[j]*v**j*(1-v)**(m-j); s += w[m-j]*c   # component k=m-j+1: P(Bin(m,v)>=j)
                if s < 1-P[q]: lo = md
                else: hi = md
            l = lo; R[r, q] = ls+(np.log(-l) if abs(xi) < 1e-9 else (np.log(np.expm1(-xi*l)/xi) if -xi*l < 700 else -xi*l-np.log(xi)))
    return R
def rhat(c):
    h = c.shape[1]//2; z = np.concatenate([c[:, :h], c[:, h:2*h]]); W = z.var(1, ddof=1).mean(); return np.sqrt((h-1)/h+z.mean(1).var(ddof=1)/W)
def fit(t, d, m=10, warm=2000, keep=500, thin=8, chains=2, seed=1, l0=None, psd=1.0):
    C = binoms(m); l0 = np.log(t.sum()/max(d.sum(), 1)) if l0 is None else l0
    r = [run(t, d, C, l0, .5, warm, keep, thin, seed*10+c, psd)[0] for c in range(chains)]
    q = [quant(x, C, np.array([.95, .99, .999])) for x in r]
    rh = max(rhat(np.array([x[:, 1] for x in r])), rhat(np.array([x[:, 1] for x in q])))
    return np.concatenate(r), np.concatenate(q), rh
