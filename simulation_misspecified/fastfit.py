"""Compiled versions of the two censored likelihoods used by egpd.models.

Same objective, penalty, starting values and optimizer (fmin) as scipy's
genpareto.fit(data, floc=0) and beta.fit(data, fb=1, floc=0, fscale=1);
only the likelihood evaluation is compiled. install() patches egpd.models.
"""
import numpy as np
from numba import njit
from scipy import optimize
from scipy.stats import beta, genpareto
import egpd.models as M
PEN = np.log(np.finfo(float).max) * 100

@njit(cache=True)
def nll_gpd(p, u, r):
    c, s = p[0], p[1]
    if not np.isfinite(c) or not s > 0: return np.inf
    tot, bad, ls = 0.0, 0, np.log(s)
    for x in u:
        z = x/s
        if z < 0 or 1+c*z <= 0: bad += 1; continue
        v = -z if c == 0 else -(c+1)*np.log1p(c*z)/c
        if np.isfinite(v): tot += v
        else: bad += 1
    for x in r:
        z = x/s
        if 1+c*z <= 0: bad += 1; continue
        v = -z if c == 0 else -np.log1p(c*z)/c
        if np.isfinite(v): tot += v
        else: bad += 1
    return -tot + bad*PEN + len(u)*ls

@njit(cache=True)
def nll_pow(p, u, r):
    k = p[0]
    if not k > 0: return np.inf
    tot, bad = 0.0, 0
    for z in u:
        v = np.log(k) + (0.0 if k == 1 else (k-1)*np.log(z))
        if np.isfinite(v): tot += v
        else: bad += 1
    for z in r:
        if z >= 1: bad += 1; continue
        v = np.log(-np.expm1(k*np.log(z))) if z > 0 else 0.0
        if np.isfinite(v): tot += v
        else: bad += 1
    return -tot + bad*PEN

@njit(cache=True)
def nll_egp(p, u, r):
    """-loglik of F = G^k, p = (log k, log sigma, xi); direct ML."""
    k, s, c = np.exp(p[0]), np.exp(p[1]), p[2]
    tot = 0.0
    for j in range(2):
        for x in (u if j == 0 else r):
            z = x/s
            if 1+c*z <= 0: return 1e10
            lsf = -z if abs(c) < 1e-10 else -np.log1p(c*z)/c
            lG = np.log(-np.expm1(lsf))
            tot += p[0]+(k-1)*lG+(1+c)*lsf-p[1] if j == 0 else np.log(-np.expm1(k*lG))
    return -tot if np.isfinite(tot) else 1e10

class _Wrap:
    def __init__(self, dist, fit): self._d, self.fit = dist, fit
    def __getattr__(self, a): return getattr(self._d, a)
def gpd_fit(data, floc=0):
    st = genpareto._fitstart(data)
    v = optimize.fmin(nll_gpd, [st[0], st[-1]], args=(data._uncensored, data._right), disp=0)
    if not v[1] > 0: raise RuntimeError("fit outside parameter space")
    return v[0], 0, v[1]
def pow_fit(data, **kw):
    if data.num_censored() == 0: return beta.fit(data._uncensored, **kw)
    v = optimize.fmin(nll_pow, [beta._fitstart(data)[0]], args=(data._uncensored, data._right), disp=0)
    if not v[0] > 0: raise RuntimeError("fit outside parameter space")
    return v[0], 1, 0, 1
def install():
    M.genpareto, M.beta = _Wrap(genpareto, gpd_fit), _Wrap(beta, pow_fit)
