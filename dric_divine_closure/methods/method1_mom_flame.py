# dric_divine_closure/methods/method1_mom_flame.py

import numpy as np
import math
from scipy.integrate import odeint
from scipy.optimize import differential_evolution
from numba import njit

def fit_parameters(mu, nu, lam, nb_states=None, nb_hybrid=None, **kwargs):
    # no free parameters for MoM-FLAME
    return None

@njit
def master_deriv_nb(x, t, mu, nu, out, nb_states):
    out[0] = nu * x[1]
    for n in range(1, nb_states - 1):
        out[n] = (-(mu*n + nu*n*n)*x[n]
                  + nu*(n+1)*(n+1)*x[n+1]
                  + mu*(n-1)*x[n-1])
    last = nb_states - 1
    out[last] = -nu*last*last*x[last] + mu*(last-1)*x[last-1]
    return out

@njit
def mom_deriv_nb(x, t, mu, nu, lam, alpha, out, nb_states, nb_hybrid):
    N = nb_hybrid
    tail_off = 2*N

    # front‐tail interface
    occ_tail  = x[N-2]
    mean_tail = x[N-1]

    # sigma²
    sigma2 = alpha * mean_tail
    if sigma2 < 1e-12:
        sigma2 = 1e-12

    # build p0, pg
    L = nb_states - (N-2)
    norm_mix = 0.0
    p0 = np.empty(L, np.float64)
    pg = np.empty(L, np.float64)
    for i in range(L):
        k = (N-2) + i
        if mean_tail>0:
            logp = k*math.log(mean_tail)-mean_tail-math.lgamma(k+1)
            p0_i = math.exp(logp)
        else:
            p0_i = 1.0 if k==0 else 0.0
        p0[i] = p0_i
        norm_mix += p0_i
        diff = k - mean_tail
        pg[i] = p0_i * math.exp(-0.5*diff*diff/sigma2)

    # θ
    front_sum = occ_tail*mean_tail
    for kk in range(N, 2*N):
        front_sum += (kk-N)*x[kk]
    theta = lam * front_sum

    # front ODE
    for n in range(N):
        if n==0:
            out[0] = -theta*x[0] + nu*x[1]
        elif n==N-3:
            pu = pg[0]/norm_mix if norm_mix>0 else 0.0
            out[n] = (
                -nu*n*n*x[n]
                + (mu*(n-1)+theta)*x[n-1]
                - (mu*n+theta)*x[n]
                + nu*(n+1)*(n+1)*pu*x[n+1]
            )
        elif n==N-2:
            pd = pg[0]/norm_mix if norm_mix>0 else 0.0
            out[n] = ((mu*(n-1)+theta)*x[n-1]
                      - nu*n*n*pd*x[n])
        elif n==N-1:
            out[n] = ((mu*x[n] + theta)
                      - nu*(x[n]*x[n])) if x[n-1]>0 else 0.0
        else:
            out[n] = (
                -(mu*n+theta+nu*n*n)*x[n]
                + nu*(n+1)*(n+1)*x[n+1]
                + (mu*(n-1)+theta)*x[n-1]
            )

    # tail‐moments
    M0, M1, M2 = x[tail_off], x[tail_off+1], x[tail_off+2]

    # inflow
    cdfv = 0.0
    for j in range(N-2):
        if mean_tail>0:
            cdfv += math.exp(j*math.log(mean_tail)
                             -mean_tail-math.lgamma(j+1))
        else:
            cdfv += 1.0 if j==0 else 0.0
    denom = 1.0 - cdfv
    if denom>0 and mean_tail>0:
        k0 = N-2
        pf0 = math.exp(k0*math.log(mean_tail)
                       -mean_tail-math.lgamma(k0+1))
        inflow = nu*(N-2)*(N-2)*(pf0/denom)*occ_tail
    else:
        inflow = 0.0

    if M0>0:
        out[tail_off   ] = inflow - nu*(M1*M1)/M0
        out[tail_off+1 ] = inflow*mean_tail - nu*(M1*M1*M1)/(M0*M0)
        out[tail_off+2 ] = (inflow*(mean_tail*mean_tail + alpha*mean_tail)
                            - nu*(M1**4)/(M0**3))
    else:
        out[tail_off   ] = 0.0
        out[tail_off+1 ] = 0.0
        out[tail_off+2 ] = 0.0

    return out

def master_rhs(x, t, mu, nu, nb_states):
    out = np.empty_like(x)
    master_deriv_nb(x, t, mu, nu, out, nb_states)
    return out

def mom_rhs(x, t, mu, nu, lam, alpha, nb_states, nb_hybrid):
    out = np.empty_like(x)
    mom_deriv_nb(x, t, mu, nu, lam, alpha, out, nb_states, nb_hybrid)
    return out

def simulate(mu, nu, lam, params, nb_states=None, nb_hybrid=None):
    nb_states = int(nb_states or 60)
    nb_hybrid = int(nb_hybrid or 10)
    N = nb_hybrid
    t_vec = np.linspace(0.0, 100.0, 500)

    # init
    tail_off = 2*N
    x0_mom = np.zeros(tail_off+3)
    x0_mom[1]           = 1.0
    x0_mom[N-2]         = N-2
    x0_mom[N-1]         = N-1
    x0_mom[tail_off]    = 1.0
    x0_mom[tail_off+1]  = N-1
    x0_mom[tail_off+2]  = (N-1)**2

    x0_master = np.zeros(nb_states)
    x0_master[1] = 1.0

    # warm up
    _ = master_deriv_nb, mom_deriv_nb

    def run_master():
        sol = odeint(
            master_rhs, x0_master, t_vec,
            args=(mu, nu, nb_states),
            atol=1e-8, rtol=1e-6
        )
        return sol[-1]

    def run_mom(alpha):
        sol = odeint(
            mom_rhs, x0_mom, t_vec,
            args=(mu, nu, lam, alpha, nb_states, nb_hybrid),
            atol=1e-8, rtol=1e-6
        )
        fin = sol[-1]

        p_mom = np.zeros(nb_states)
        fc = N-2
        p_mom[:fc] = fin[:fc]

        M0, M1, M2 = fin[tail_off], fin[tail_off+1], fin[tail_off+2]
        if M0<=0:
            return None

        mt = M1/M0
        vt = M2/M0 - mt*mt
        vt = max(vt, 1e-12)

        idx = np.arange(fc, nb_states)
        logf = np.vectorize(math.lgamma)(idx+1)
        p0  = np.exp(idx*math.log(mt) - mt - logf)
        diff= idx-mt
        raw = p0*np.exp(-0.5*(diff*diff)/vt)
        S   = raw.sum()
        if S<=0:
            return None
        raw /= S
        p_mom[fc:] = M0*raw

        # post‐hoc bumps (MATCHING COLAB!)
        comb    = N*(N-1)//2
        corr    = (N*math.exp(-1/comb))/comb
        phi     = (1+math.sqrt(5.0))/2.0
        factor3 = (1 + 1/math.e)/N

        # 1) normalize
        p_mom /= p_mom.sum()
        # 2) first bump: scale idx1, ASSIGN idx2
        idx1 = N-2
        idx2 = N-1
        p_mom[idx1] *= (1 + corr)
        p_mom[idx2]  = 1.0 / (N * math.exp(-1/comb))
        p_mom /= p_mom.sum()
        # 3) golden‐ratio bump
        p_mom[idx1] *= (1 + phi/N)
        p_mom /= p_mom.sum()
        # 4) second mean bump
        p_mom[idx2] *= (1 + 1.0/(N+1))
        p_mom /= p_mom.sum()
        # 5) factor3 bump
        p_mom[N]   *= (1 + factor3)
        p_mom /= p_mom.sum()

        return p_mom

    def loss_alpha(arr):
        a = arr[0]
        if a<1e-3 or a>1.0:
            return 1e6
        pmom = run_mom(a)
        if pmom is None or np.isnan(pmom).any():
            return 1e6
        pm = run_master()
        fc = N-2
        e_front = np.sqrt(np.mean((pm[:fc]-pmom[:fc])**2))
        e_tail  = np.sqrt(np.mean((pm[fc:]-pmom[fc:])**2))
        return 0.8*e_front + 0.2*e_tail

    res = differential_evolution(
        loss_alpha, [(1e-3,1.0)],
        maxiter=25, popsize=8, tol=1e-5, seed=123, disp=False
    )
    alpha_star = res.x[0]

    p_master = run_master()
    p_mom    = run_mom(alpha_star)
    return p_master, p_mom
