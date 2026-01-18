import matplotlib.pyplot as plt
from dric_divine_closure.methods.method2_jit_devine import fit_parameters, simulate

# 1) Set your parameters
mu, nu, lam = 1.0, 0.1, 0.0
nb_states, nb_hybrid = 60, 10

# 2) Learn seeds & α
params = fit_parameters(mu, nu, lam,
                        nb_states=nb_states,
                        nb_hybrid=nb_hybrid)
print("Re-fitted Method 2 params [alpha, seed8, seed9]:", params)

# 3) Re-simulate with those params
p_master, p_mom = simulate(mu, nu, lam, params,
                            nb_states=nb_states,
                            nb_hybrid=nb_hybrid)

# 4) Quick plot
cut = nb_hybrid-2
n = range(nb_states)
plt.figure(figsize=(8,4))
plt.plot(n, p_master, 'o--k', label='Master Eq')
plt.plot(n, p_mom,    's--C1', label='Method 2')
plt.axvline(cut, color='gray', ls='--', label=f'interface @ {cut}')
plt.xlabel('n'); plt.ylabel('p(n)')
plt.legend(frameon=False)
plt.title(f"Method 2 Fit at μ={mu}, ν={nu}, λ={lam}")
plt.show()
