 #dric_divine_closure/methods/method3_phi_flame.py

import numpy as np
import math
from scipy.integrate import odeint
from scipy.stats import poisson
from scipy.optimize import differential_evolution, minimize
from numba import njit

# ─── Defaults ────────────────────────────────────────────────────────────────
NB_STATES_DEFAULT = 60
NB_HYBRID_DEFAULT = 10

# interface index N and array sizes
N        = NB_HYBRID_DEFAULT              # interface at n=N-2
tail_off = 2 * N
D        = tail_off + 3                   # dimension of the mixed‐front/tail state

# fixed golden‐ratio α = 1/φ
phi   = (1.0 + math.sqrt(5.0)) / 2.0
alpha = phi - 1.0

# time vector for both FLAME and master integrations
t_vec = np.linspace(0.0, 100.0, 500)

# precompute 1/k! for Poisson tails
inv_fact = np.ones(NB_STATES_DEFAULT, dtype=np.float64)
for k in range(1, NB_STATES_DEFAULT):
    inv_fact[k] = inv_fact[k-1] / k

# ─── Baseline initial conditions ─────────────────────────────────────────────
_base = np.zeros(D, dtype=np.float64)
_base[1]          = 1.0          # seed front at n=1
_base[tail_off]   = 1.0          # M0
_base[tail_off+1] = N - 1.0      # M1
_base[tail_off+2] = (N - 1.0)**2  # M2

x0_master = np.zeros(NB_STATES_DEFAULT, dtype=np.float64)
x0_master[1] = 1.0                # full-master seed

# ─── 1) JIT’d FLAME+moments RHS with fixed α ────────────────────────────────
@njit
def flame_rhs_fixed(x, t, mu, nu, lam):
    dx = np.zeros(D, dtype=np.float64)

    occ_tail  = x[N-2]
    mean_tail = x[N-1]
    sigma2    = max(alpha * mean_tail, 1e-12)

    # build Poisson pmf + Gaussian smoothing
    L = NB_STATES_DEFAULT - (N - 2)
    p0sum = 0.0
    pg = np.empty(L, dtype=np.float64)
    for i in range(L):
        k = (N - 2) + i
        p0 = math.exp(-mean_tail) * (mean_tail**k) * inv_fact[k]
        p0sum += p0
        pg[i]  = p0 * math.exp(-0.5 * ((k - mean_tail)**2) / sigma2)
    if p0sum > 0.0:
        for i in range(L):
            pg[i] /= p0sum

    # θ from front‐sum
    front_sum = occ_tail * mean_tail
    for k in range(N, 2 * N):
        front_sum += (k - N) * x[k]
    theta = lam * front_sum

    # front subsystem n=0..N-1
    for n in range(N):
        if n == 0:
            dx[n] = -(mu * 0 + theta)*x[n] + nu * x[n+1]
        elif n == N - 3:
            pu = pg[1]
            dx[n] = (-(nu * n * n) * x[n]
                     + (mu * (n-1) + theta) * x[n-1]
                     - (mu * n + theta) * x[n]
                     + nu * (n+1)*(n+1) * pu * x[n+1])
        elif n == N - 2:
            pd = pg[0]
            dx[n] = (mu * (n-1) + theta) * x[n-1] - nu * n * n * pd * x[n]
        elif n == N - 1:
            dx[n] = (mu * x[n] + theta) - nu * x[n]*x[n] if x[n-1] > 0 else 0.0
        else:
            dx[n] = (-(mu * n + theta + nu * n * n) * x[n]
                     + nu * (n+1)*(n+1) * x[n+1]
                     + (mu * (n-1) + theta) * x[n-1])

    # tail‐moments
    M0 = x[tail_off]
    M1 = x[tail_off+1]
    M2 = x[tail_off+2]

    # conditional Poisson inflow
    denom2 = 0.0
    for j in range(N-2):
        denom2 += math.exp(-mean_tail) * (mean_tail**j) * inv_fact[j]
    p0_nd = math.exp(-mean_tail) * (mean_tail**(N-2)) * inv_fact[N-2]
    if denom2 > 0.0:
        p0_nd /= denom2
    inflow = nu*(N-2)*(N-2)*p0_nd*occ_tail if mean_tail > 0 else 0.0

    if M0 > 0:
        dx[tail_off]   = inflow - nu*(M1*M1)/M0
        dx[tail_off+1] = inflow * mean_tail - nu*(M1**3)/(M0*M0)
        dx[tail_off+2] = (inflow*(mean_tail*mean_tail + alpha*mean_tail)
                          - nu*(M1**4)/(M0**3))
    else:
        dx[tail_off] = dx[tail_off+1] = dx[tail_off+2] = 0.0

    return dx

# Pre‐warm Numba
try:
    _ = flame_rhs_fixed(np.zeros(D, dtype=np.float64), 0.0, 1.0, 0.1, 0.0)
except:
    pass

# ─── 2) Build p_mom from mixed‐system state ─────────────────────────────────
def build_p_mom(x):
    p = np.zeros(NB_STATES_DEFAULT, dtype=np.float64)
    cut = N - 2
    p[:cut] = x[:cut]

    M0 = x[tail_off]
    if M0 <= 0:
        return p

    M1 = x[tail_off+1]
    M2 = x[tail_off+2]
    mt = M1 / M0
    vt = max(M2/M0 - mt*mt, 1e-12)

    idx = np.arange(cut, NB_STATES_DEFAULT)
    tail = poisson.pmf(idx, mt) * np.exp(-0.5*((idx-mt)**2)/vt)
    s = tail.sum()
    if s > 0:
        tail /= s
    p[cut:] = M0 * tail
    return p / p.sum()

# ─── 3) λ‐coupled Master RHS ────────────────────────────────────────────────
def coupled_master_rhs(x, t, mu, nu, lam):
    dx = np.zeros_like(x)
    occ_tail = x[N-2]
    tail = x[N-1:]
    M0 = tail.sum()
    mean_tail = (np.arange(N-1, len(x)) @ tail) / M0 if M0 > 0 else 0.0

    theta = occ_tail * mean_tail
    for k in range(N, 2 * N):
        theta += (k - N) * x[k]
    theta *= lam

    for n in range(len(x)):
        if n == 0:
            dx[n] = nu * x[1] - theta * x[0]
        elif n == len(x)-1:
            dx[n] = (-nu*n*n*x[n]
                     + mu*(n-1)*x[n-1]
                     + theta*x[n-1]
                     - theta*x[n])
        else:
            dx[n] = (-(mu*n + nu*n*n)*x[n]
                     + nu*(n+1)*(n+1)*x[n+1]
                     + mu*(n-1)*x[n-1]
                     + theta*x[n-1]
                     - theta*x[n])
    return dx

# ─── 4) Module‐level loss for multiprocessing ────────────────────────────────
def _loss_seeds_module(seeds, mu, nu, lam, p_master):
    s8, s9 = seeds
    x0 = _base.copy()
    x0[N-2], x0[N-1] = s8, s9
    sol = odeint(flame_rhs_fixed, x0, t_vec, args=(mu, nu, lam))
    p_mom = build_p_mom(sol[-1])
    fe = math.sqrt(np.mean((p_master[:N-2] - p_mom[:N-2])**2))
    te = math.sqrt(np.mean((p_master[N-2:] - p_mom[N-2:])**2))
    return 0.8*fe + 0.2*te

# ─── 5) Fit just the 2 seeds via DE + local refine ─────────────────────────
def fit_parameters(mu, nu, lam,
                   nb_states=None, nb_hybrid=None, **kwargs):
    # compute true master distribution once
    p_master = odeint(
        coupled_master_rhs,
        x0_master,
        t_vec,
        args=(mu, nu, lam)
    )[-1]

    bounds = [(0.0, nb_hybrid or N), (0.0, nb_hybrid or N)]
    res = differential_evolution(
        _loss_seeds_module,
        bounds,
        args=(mu, nu, lam, p_master),
        popsize=12,
        maxiter=25,
        tol=1e-5,
        seed=1,
        workers=-1,
        updating='deferred',
        polish=False
    )

    ref = minimize(
        _loss_seeds_module,
        res.x,
        args=(mu, nu, lam, p_master),
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol":1e-8}
    )

    s8_opt, s9_opt = ref.x
    return [float(s8_opt), float(s9_opt)]

# ─── 6) simulate() entry point for selectors & GUI ─────────────────────────
def simulate(mu, nu, lam, params,
             nb_states=None, nb_hybrid=None, **kwargs):
    s8, s9 = params
    x0 = _base.copy()
    x0[N-2], x0[N-1] = s8, s9

    sol   = odeint(flame_rhs_fixed, x0, t_vec, args=(mu, nu, lam))
    p_mom = build_p_mom(sol[-1])

    solm  = odeint(coupled_master_rhs, x0_master, t_vec, args=(mu, nu, lam))
    p_master = solm[-1]

    return p_master, p_mom