#!/usr/bin/env python3
"""
sweep_mom_at_zero.py

Sweep over a range of μ/ν ratios at λ=0, comparing the Master distribution
to the MoM‐FLAME closure (moments‐only closure) and recording the RMSE.
"""

import numpy as np
from multiprocessing import Pool
from functools import partial

from scipy.integrate import odeint

from dric_divine_closure.selectors import ClosureSelector


def total_rmse(p_master, p_closure):
    """
    Compute the RMSE between two probability vectors, but if either
    is None (e.g. the solver failed), return +inf rather than crashing.
    """
    if p_master is None or p_closure is None:
        return np.inf
    # ensure same length
    if len(p_master) != len(p_closure):
        return np.inf
    # compute RMSE
    return np.sqrt(np.mean((p_master - p_closure) ** 2))


def _compute_for_m(mu, nu, lam, m, nb_states, nb_hybrid):
    """
    Worker function for a single ratio m = μ/ν.
    Returns (m, rmse) tuple.
    """
    # build the shared ClosureSelector at λ=0
    cs = ClosureSelector(mu=mu, nu=nu, lam=lam,
                         nb_states=nb_states,
                         nb_hybrid=nb_hybrid)

    # run the fixed‐λ sweep (no override, criterion='auto')
    try:
        _, _, best = cs.select_and_run(criterion='auto', override=None,
                                       verbose=False,
                                       # we want to force the selection at this single ratio,
                                       # so temporarily override μ/ν to m and λ stays lam:
                                       override_fixed_ratio=(m, lam))
    except Exception:
        # if selection fails, we can't get p_closure
        return m, np.inf

    # now get the two distributions
    runner = cs._methods['method1']['run']  # MoM‐FLAME
    p_master, p_closure = runner(mu, nu, lam, best,
                                 nb_states=nb_states,
                                 nb_hybrid=nb_hybrid)

    # compute the RMSE
    rm = total_rmse(p_master, p_closure)
    return m, rm


def sweep_at_zero(mu=1.0, nu=0.1, lam=0.0,
                  nb_states=60, nb_hybrid=10,
                  m_vals=None, nprocs=None):
    """
    Sweep μ/ν ratios (m_vals) at fixed λ=0. Collect RMSEs
    between master and moments‐only closure.
    """
    if m_vals is None:
        # logarithmically spaced ratios from 0.1 to 100
        m_vals = np.logspace(-1, 2, 50)

    # build args
    args = [(mu, nu, lam, m, nb_states, nb_hybrid) for m in m_vals]

    # launch pool
    with Pool(processes=nprocs) as pool:
        results = pool.starmap(_compute_for_m, args)

    # sort and unpack
    results.sort(key=lambda x: x[0])
    ms, rmses = zip(*results)

    # print or save
    for m, rm in results:
        print(f"μ/ν = {m:6.3f} → RMSE = {rm:.3e}")

    return np.array(ms), np.array(rmses)


if __name__ == "__main__":
    # example usage
    sweep_at_zero()
