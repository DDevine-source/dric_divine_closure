import numpy as np
from scipy.integrate import odeint
from scipy.stats      import poisson

def fit_parameters(mu, nu, lam, nb_states=None, nb_hybrid=None, **kwargs):
    # no free parameters here
    return None

def simulate(mu, nu, lam, params, nb_states, nb_hybrid):
    # time grid
    t = np.linspace(0, 100.0, 4)

    # initial FLAME‐MoM “mean‐only” state
    N = nb_hybrid
    x0 = np.zeros(2*N)
    x0[1]       = 1.0
    x0[N-1]     = N-1.0
    x0[N]       = 1.0
    x0[-1]      = N-1.0

    def flame_rhs(x, t):
        dx = np.zeros_like(x)
        mean_tail = x[N-1]
        occ_tail  = x[N-2]
        theta = occ_tail * mean_tail
        for k in range(N, 2*N-2):
            theta += (k-N)*x[k]
        theta *= lam

        # front block
        for n in range(N):
            if n == 0:
                dx[n] = - (mu*n + theta)*x[n] + nu*x[n+1]
            elif n == N-3:
                pmf   = poisson.pmf(n+1, mean_tail)
                norm  = 1 - poisson.cdf(N-3, mean_tail)
                pmf  /= (norm if norm>0 else 1.0)
                dx[n]  = (-(nu*n*n)*x[n]
                         + (mu*(n-1)+theta)*x[n-1]
                         - (mu*n+theta)*x[n]
                         + nu*(n+1)**2 * pmf * x[n+1])
            elif n == N-2:
                pmf   = poisson.pmf(n, mean_tail)
                norm  = 1 - poisson.cdf(N-3, mean_tail)
                pmf  /= (norm if norm>0 else 1.0)
                dx[n]  = (mu*(n-1)+theta)*x[n-1] - nu*n*n*pmf*x[n]
            elif n == N-1:
                dx[n] = (mu*x[n] + theta) - nu*x[n]*x[n] if x[n-1]>0 else 0
            else:
                dx[n] = (-(mu*n + theta + nu*n*n)*x[n]
                         + nu*(n+1)**2 * x[n+1]
                         + (mu*(n-1)+theta)*x[n-1])
        return dx

    sol_front = odeint(flame_rhs, x0, t)
    xf = sol_front[-1]

    # rebuild p_mom from xf
    p_mom = np.zeros(nb_states)
    p_mom[:N-2] = xf[:N-2]
    occ_tail = xf[N-2]
    mean_tail = xf[N-1]
    tail_norm = 1 - poisson.cdf(N-3, mean_tail)
    for n in range(N-2, nb_states):
        pmf    = poisson.pmf(n, mean_tail) / (tail_norm if tail_norm>0 else 1.0)
        p_mom[n] = occ_tail * pmf

    # normalize
    p_mom /= p_mom.sum()

    # ── clip tiny negatives to zero
    p_mom = np.clip(p_mom, 0.0, None)


    # full master eqn
    def master_rhs(x, t):
        dx = np.zeros_like(x)
        for n in range(len(x)):
            if n==0:
                dx[n] = nu * x[n+1]
            elif n==len(x)-1:
                dx[n] = -nu*n*n*x[n] + mu*(n-1)*x[n-1]
            else:
                dx[n] = (-(mu*n + nu*n*n)*x[n]
                         + nu*(n+1)**2 * x[n+1]
                         + mu*(n-1)*x[n-1])
        return dx

    x0m = np.zeros(nb_states)
    x0m[1] = 1.0
    solm = odeint(master_rhs, x0m, t)
    p_master = solm[-1]

    # normalize master too (just to be safe)
    p_master /= p_master.sum()

    # ── clip tiny negatives to zero
    p_master = np.clip(p_master, 0.0, None)

    return p_master, p_mom
