# dric_divine_closure/data_generate.py

import os
import numpy as np
from dric_divine_closure.selectors import ClosureSelector

def compute_grids(m_vals, lam_vals):
    delta_phi     = np.zeros((len(lam_vals), len(m_vals)))
    delta_contour = np.zeros_like(delta_phi)
    mask          = np.zeros_like(delta_phi, dtype=int)

    for i, lam in enumerate(lam_vals):
        for j, m in enumerate(m_vals):
            # pick nu=1 so that μ/ν = m  →  μ=m, ν=1
            mu, nu = float(m), 1.0
            cs = ClosureSelector(mu, nu, lam)

            # φ‐closure log-likelihood
            _, _, params_phi = cs.select_and_run(override="method3")
            p_master, p_phi  = cs._methods["method3"]["run"](mu,nu,lam,params_phi,60,10)
            L_phi = np.sum(p_master * np.log(p_phi + 1e-12))

            # pure‐Poisson log-likelihood (method0)
            _, _, params_p   = cs.select_and_run(override="method0")
            _, p_pois        = cs._methods["method0"]["run"](mu,nu,lam,params_p,60,10)
            L_pois           = np.sum(p_master * np.log(p_pois + 1e-12))

            Δ = L_pois - L_phi
            delta_phi[i,j]     = Δ
            delta_contour[i,j] = Δ
            mask[i,j]          = int(Δ > 0)

    return delta_phi, delta_contour, mask

def main():
    # 1) build your axes
    m_vals   = np.logspace(-1, 2, 200)   # μ/ν from 0.1 to 100
    lam_vals = np.logspace(-4, -1, 200)  # λ from 1e-4 to 1e-1

    # 2) compute the three grids
    delta_phi, delta_contour, mask = compute_grids(m_vals, lam_vals)

    # 3) save them all into data/
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)

    np.save(os.path.join(data_dir, "m_vals.npy"),           m_vals)
    np.save(os.path.join(data_dir, "lam_vals.npy"),         lam_vals)
    np.save(os.path.join(data_dir, "delta_phi_grid.npy"),     delta_phi)
    np.save(os.path.join(data_dir, "delta_contour_grid.npy"), delta_contour)
    np.save(os.path.join(data_dir, "mask_grid.npy"),          mask)

    print("✅ saved all .npy grids into", data_dir)

if __name__ == "__main__":
    main()
