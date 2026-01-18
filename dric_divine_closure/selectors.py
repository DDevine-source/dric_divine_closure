# dric_divine_closure/dric_divine_closure/selectors.py

import numpy as np
from .methods.method0_mean_flame import simulate as run_method0, fit_parameters as fit0
from .methods.method1_mom_flame  import simulate as run_method1, fit_parameters as fit1
from .methods.method2_som_flame import simulate as run_method2, fit_parameters as fit2
from .methods.method3_phi_flame  import simulate as run_method3, fit_parameters as fit3

def pick_closure_method(mu, nu, lam):
    m = mu / nu
    if   lam <= 1e-4:
        if     m <   2.0: return 'method3'
        elif   m <= 50.0: return 'method0'
        else:             return 'method3'
    elif lam <= 1e-3:
        if     m <   0.5: return 'method3'
        elif   m <= 80.0: return 'method0'
        else:             return 'method3'
    elif lam <= 1e-2:
        if     m <   0.3: return 'method3'
        elif   m <=100.0: return 'method0'
        else:             return 'method3'
    elif lam <= 1e-1:
        if   5.0 <= m <= 20.0: return 'method2'
        if   m <   0.2   or m > 80.0: return 'method3'
        return 'method0'
    elif lam <= 1.0:
        if   8.0 <= m <= 15.0: return 'method2'
        if   m <   0.2   or m > 80.0: return 'method3'
        return 'method0'
    else:
        return 'method0' if m <= 80.0 else 'method3'

class ClosureSelector:
    def __init__(self, mu, nu, lam, nb_states=60, nb_hybrid=10):
        self.mu        = mu
        self.nu        = nu
        self.lam       = lam
        self.nb_states = nb_states
        self.nb_hybrid = nb_hybrid
        self.m         = mu/nu
        self._methods  = {
            'method0': {'run': run_method0, 'fit': fit0},
            'method1': {'run': run_method1, 'fit': fit1},
            'method2': {'run': run_method2, 'fit': fit2},
            'method3': {'run': run_method3, 'fit': fit3},
        }

    def select_and_run(self,
            criterion='auto',
            override=None,
            **kwargs
    ):
        # 1) override
        if override in self._methods:
            key = override

        # 2) auto
        elif criterion=='auto':
            key = pick_closure_method(self.mu, self.nu, self.lam)

        # 3) compare metrics
        else:
            results = {}
            for k,meth in self._methods.items():
                params = meth['fit'](
                    self.mu, self.nu, self.lam,
                    self.nb_states, self.nb_hybrid,
                    **kwargs
                )
                pm, pc = meth['run'](
                    self.mu, self.nu, self.lam,
                    params,
                    nb_states=self.nb_states,
                    nb_hybrid=self.nb_hybrid
                )
                metrics = self._compute_metrics(pm, pc)
                results[k] = (params, metrics)

            if   criterion=='best_front':
                key = min(results, key=lambda k: results[k][1]['rmse_front'])
            elif criterion=='best_front_nozero':
                key = min(results, key=lambda k: results[k][1]['_raw_front'])
            elif criterion=='best_tail':
                key = min(results, key=lambda k: results[k][1]['rmse_tail'])
            elif criterion=='best_total':
                key = min(results, key=lambda k: results[k][1]['rmse_total'])
            else:
                raise ValueError(f"Unknown criterion {criterion!r}")

            params,metrics = results[key]
            return key, metrics, params

        # run the chosen one
        params = self._methods[key]['fit'](
            self.mu, self.nu, self.lam,
            self.nb_states, self.nb_hybrid,
            **kwargs
        )
        pm, pc = self._methods[key]['run'](
            self.mu, self.nu, self.lam,
            params,
            nb_states=self.nb_states,
            nb_hybrid=self.nb_hybrid
        )
        return key, self._compute_metrics(pm,pc), params

    def _compute_metrics(self, pm, pc):
        fc = self.nb_hybrid - 2
        rmse_total = np.sqrt(np.mean((pm-pc)**2))
        rmse_front = np.sqrt(np.mean((pm[:fc]-pc[:fc])**2))
        rmse_tail  = np.sqrt(np.mean((pm[fc:]-pc[fc:])**2))
        mae_total  = np.mean(np.abs(pm-pc))
        eps = 1e-12
        msk = (pm>eps)&(pc>eps)
        kld_total  = np.sum((pm[msk]+eps)*np.log((pm[msk]+eps)/(pc[msk]+eps)))
        raw_front  = ( np.inf if fc<2 else
                       np.sqrt(np.mean((pm[1:fc]-pc[1:fc])**2)) )
        return {
          'rmse_total': rmse_total,
          'rmse_front': rmse_front,
          'rmse_tail' : rmse_tail,
          'mae_total' : mae_total,
          'kld_total' : kld_total,
          '_raw_front': raw_front
        }


