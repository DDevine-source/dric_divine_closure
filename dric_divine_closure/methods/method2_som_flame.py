# dric_divine_closure/methods/method2_som_flame.py

import numpy as np
import math
from scipy.integrate import odeint
from scipy.optimize import differential_evolution, minimize
from numba import njit

NB_STATES_DEFAULT = 30
NB_HYBRID_DEFAULT = 10

def _compute_constants(N):
    comb    = N*(N-1)//2
    corr    = (N * math.exp(-1/comb)) / comb
    phi     = (1 + math.sqrt(5.0)) / 2.0
    factor3 = (1.0 + 1.0/math.e) / N
    return comb, corr, phi, factor3

@njit
def master_deriv_nb(x, t, mu, nu, nb_states, out):
    out[0] = nu * x[1]
    for n in range(1, nb_states-1):
        out[n] = (-(mu*n + nu*n*n)*x[n]
                  + nu*(n+1)*(n+1)*x[n+1]
                  + mu*(n-1)*x[n-1])
    last = nb_states-1
    out[last] = -nu*last*last*x[last] + mu*(last-1)*x[last-1]
    return out

@njit
def mom_deriv_nb(x, t, mu, nu, lamb, alpha, N, nb_states, out):
    tail_off   = 2 * N
    occ_tail   = x[N-2]
    mean_tail  = x[N-1]

    # clamp sigma²
    sigma2 = alpha * mean_tail
    if sigma2 < 1e-12:
        sigma2 = 1e-12

    # build Poisson pmf + Gaussian smoothing
    L = nb_states - (N-2)
    norm_p0 = 0.0
    p0  = np.empty(L, dtype=np.float64)
    pg  = np.empty(L, dtype=np.float64)
    for i in range(L):
        k = (N-2) + i
        if mean_tail>0.0:
            log_p0 = k*math.log(mean_tail) - mean_tail - math.lgamma(k+1)
            p0_i = math.exp(log_p0)
        else:
            p0_i = 1.0 if k==0 else 0.0
        p0[i] = p0_i
        norm_p0 += p0_i
        pg[i] = p0_i * math.exp(-0.5*(k-mean_tail)**2/sigma2)
    if norm_p0>0.0:
        for i in range(L):
            pg[i] /= norm_p0

    # θ from front‐sum
    front_sum = occ_tail*mean_tail
    for kk in range(N, 2*N):
        front_sum += (kk-N)*x[kk]
    theta = lamb*front_sum

    # front ODEs
    for n in range(N):
        if n==0:
            out[n] = -(mu*0+theta)*x[n] + nu*x[1]

        elif n==N-3:
            # **FIX: use pg[0], not pg[1]**
            pu = pg[0] if norm_p0>0.0 else 0.0
            out[n] = (-(nu*n*n)*x[n]
                      + (mu*(n-1)+theta)*x[n-1]
                      - (mu*n+theta)*x[n]
                      + nu*(n+1)*(n+1)*pu*x[n+1])

        elif n==N-2:
            pd = pg[0] if norm_p0>0.0 else 0.0
            out[n] = (mu*(n-1)+theta)*x[n-1] - nu*n*n*pd*x[n]

        elif n==N-1:
            out[n] = ((mu*x[n] + theta) - nu*(x[n]*x[n])) if x[n-1]>0.0 else 0.0

        else:
            out[n] = (-(mu*n+theta+nu*n*n)*x[n]
                      + nu*(n+1)*(n+1)*x[n+1]
                      + (mu*(n-1)+theta)*x[n-1])

    # tail‐moments
    M0, M1, M2 = x[tail_off], x[tail_off+1], x[tail_off+2]
    cdf = 0.0
    for j in range(N-2):
        if mean_tail>0.0:
            cdf += math.exp(j*math.log(mean_tail) - mean_tail - math.lgamma(j+1))
        else:
            cdf += (1.0 if j==0 else 0.0)
    denom = 1.0 - cdf
    if denom>0.0 and mean_tail>0.0:
        num = math.exp((N-2)*math.log(mean_tail) - mean_tail - math.lgamma(N-1))
        inflow = nu*(N-2)*(N-2)*(num/denom)*occ_tail
    else:
        inflow = 0.0

    if M0>0.0:
        out[tail_off]   = inflow - nu*(M1*M1)/M0
        out[tail_off+1] = inflow*mean_tail - nu*(M1**3)/(M0*M0)
        out[tail_off+2] = (inflow*(mean_tail*mean_tail + alpha*mean_tail)
                           - nu*(M1**4)/(M0**3))
    else:
        out[tail_off] = out[tail_off+1] = out[tail_off+2] = 0.0

    return out

def master_rhs(x, t, mu, nu, nb_states):
    out = np.empty_like(x)
    master_deriv_nb(x, t, mu, nu, nb_states, out)
    return out

def mom_rhs(x, t, mu, nu, lamb, alpha, N, nb_states):
    out = np.empty_like(x)
    mom_deriv_nb(x, t, mu, nu, lamb, alpha, N, nb_states, out)
    return out

def simulate(mu, nu, lamb, params, *, nb_states=None, nb_hybrid=None):
    if nb_states is None: nb_states = NB_STATES_DEFAULT
    if nb_hybrid is None: nb_hybrid = NB_HYBRID_DEFAULT
    N = nb_hybrid
    comb, corr, phi, factor3 = _compute_constants(N)

    alpha, seed8, seed9 = params
    tail_off = 2*N

    # --- mixed‐front/tail initial
    x0 = np.zeros(tail_off+3)
    x0[1]            = 1.0
    x0[N-2], x0[N-1]= seed8, seed9
    x0[tail_off]     = 1.0
    x0[tail_off+1]   = N-1
    x0[tail_off+2]   = (N-1)**2

    t_vec = np.linspace(0.0, 100.0, 500)
    sol_mom = odeint(mom_rhs, x0, t_vec,
                     args=(mu, nu, lamb, alpha, N, nb_states),
                     atol=1e-8, rtol=1e-6)
    final = sol_mom[-1]

    # rebuild p_mom
    p_mom = np.zeros(nb_states)
    cut = N-2
    p_mom[:cut] = final[:cut]

    M0, M1, M2 = final[tail_off], final[tail_off+1], final[tail_off+2]
    if M0<=0:
        return np.full(nb_states,np.nan), p_mom

    mt = M1/M0
    vt = M2/M0 - mt*mt
    if vt<1e-12: vt = 1e-12

    idx = np.arange(cut, nb_states)
    logf = np.vectorize(math.lgamma)(idx+1)
    raw = np.exp(idx*np.log(mt) - mt - logf) * np.exp(-0.5*(idx-mt)**2/vt)
    if raw.sum()<=0:
        return np.full(nb_states,np.nan), p_mom
    raw /= raw.sum()
    p_mom[cut:] = M0*raw
    p_mom /= p_mom.sum()

    # bumps
    p_mom[cut]    *= 1 + corr;          p_mom /= p_mom.sum()
    p_mom[cut+1]  = 1.0/(N*math.exp(-1/comb)); p_mom /= p_mom.sum()
    p_mom[cut]    *= 1 + phi/N;         p_mom /= p_mom.sum()
    p_mom[cut+1]  *= 1 + 1/(N+1);       p_mom /= p_mom.sum()
    p_mom[N]      *= 1 + factor3;       p_mom /= p_mom.sum()

    # --- full master initial (must seed index 1!)
    x0_master = np.zeros(nb_states)
    x0_master[1] = 1.0

    sol_master = odeint(master_rhs, x0_master, t_vec,
                        args=(mu, nu, nb_states),
                        atol=1e-8, rtol=1e-6)
    p_master = sol_master[-1]

    return p_master, p_mom

def fit_parameters(mu, nu, lamb, nb_states=None, nb_hybrid=None, **kwargs):
    if nb_states is None: nb_states = NB_STATES_DEFAULT
    if nb_hybrid is None: nb_hybrid = NB_HYBRID_DEFAULT

    def _loss(arr):
        alpha, s8, s9 = arr
        if not (1e-3<=alpha<=1.0 and 0<=s8<=nb_hybrid and 0<=s9<=nb_hybrid):
            return 1e6
        pm, pc = simulate(mu, nu, lamb, [alpha, s8, s9],
                           nb_states=nb_states, nb_hybrid=nb_hybrid)
        if np.isnan(pm).any() or np.isnan(pc).any(): return 1e6
        if abs(pm.sum()-1)>1e-3 or abs(pc.sum()-1)>1e-3: return 1e6
        fc = nb_hybrid-2
        fe = math.sqrt(np.mean((pm[:fc]-pc[:fc])**2))
        te = math.sqrt(np.mean((pm[fc:]-pc[fc:])**2))
        return 0.8*fe + 0.2*te

    bounds = [(1e-3,1.0),(0.0,nb_hybrid),(0.0,nb_hybrid)]
    res = differential_evolution(_loss, bounds,
                                 maxiter=30, popsize=10,
                                 tol=1e-5, seed=123,
                                 disp=True, polish=False)
    ref = minimize(_loss, res.x, method="L-BFGS-B",
                   bounds=bounds, options={"ftol":1e-8})
    a_opt, s8_opt, s9_opt = ref.x
    print(f"→ [fit_parameters] polished α={a_opt:.4f}, seed8={s8_opt:.4f}, seed9={s9_opt:.4f}")
    return [float(a_opt), float(s8_opt), float(s9_opt)]
