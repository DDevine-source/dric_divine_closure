# examples/debug_method2.py

import sys, os
# ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dric_divine_closure.methods.method2_som_flame import simulate, fit_parameters
import numpy as np

if __name__ == "__main__":
    mu, nu, lam = 1.0, 0.1, 0.0
    nb_states, nb_hybrid = 30, 10

    # 1) Fit α, seed8, seed9
    params = fit_parameters(mu, nu, lam, nb_states=nb_states, nb_hybrid=nb_hybrid)
    print("→ fit_parameters() returned:", params)

    # 2) Re‐simulate
    p_master, p_mom = simulate(mu, nu, lam, params,
                                nb_states=nb_states,
                                nb_hybrid=nb_hybrid)

    # 3) Compute metrics
    rmse_total = np.sqrt(np.mean((p_master - p_mom)**2))
    front_cut  = nb_hybrid - 2
    rmse_front = np.sqrt(np.mean((p_master[:front_cut] - p_mom[:front_cut])**2))
    rmse_tail  = np.sqrt(np.mean((p_master[front_cut:] - p_mom[front_cut:])**2))
    print(f"RMSE total={rmse_total:.3e}, front={rmse_front:.3e}, tail={rmse_tail:.3e}")
