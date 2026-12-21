"""Two checks quoted in the paper that are not part of the notebooks.

1. Share of the Adam-SGD computing time spent in objective-gradient evaluations (Table of the time breakdown):
   the Adam-SGD run of notebook 01 is repeated with a timer around each evaluation.
2. Posterior correlation of the Antoine constants in the VLE reference model (Section 4.4): Laplace (Gauss-Newton)
   covariance at the variational mean, compared with the mean-field standard deviations.

Run from this folder:  python supplementary_checks.py   (about 3 minutes on a laptop CPU)
"""
import json
import time

import numpy as np


def cells(name):
    return ["".join(c["source"]) for c in json.load(open(name))["cells"] if c["cell_type"] == "code"]


# 1. Adam-SGD time breakdown (notebook 01) -------------------------------------------------------------
src = cells("01_VI_PCML_Microkinetic_Model.ipynb")
g = {}
i_sgd = next(i for i, s in enumerate(src) if s.startswith("def adam_sgd"))
for s in src[:i_sgd]:
    exec(s, g)
sgd = src[i_sgd].replace(
    "val, g = J_obs_value_and_grad(w, eps, Y_FIT[i], PHI0_J, T_FIT[i], ALPHA, BETA, N_OBS)",
    "_t = time.perf_counter(); val, g = J_obs_value_and_grad(w, eps, Y_FIT[i], PHI0_J, T_FIT[i], ALPHA, BETA, N_OBS); "
    "g = [np.asarray(x) for x in g]; val = float(val); TGRAD[0] += time.perf_counter() - _t")
assert "TGRAD" in sgd
g["TGRAD"], g["time"] = [0.0], time
exec(sgd, g)
jnp = g["jnp"]
g["PHI0_J"] = jnp.asarray(g["PHI0"])
W0 = [np.full(g["P"], 0.5), np.full(g["P"], -3.0)]
_ = g["J_obs_value_and_grad"]([jnp.asarray(v) for v in W0], np.zeros(g["P"]), g["Y_FIT"][0], g["PHI0_J"], g["T_FIT"][0],
                              g["ALPHA"], g["BETA"], g["N_OBS"])
t0 = time.perf_counter()
w, hist, n = g["adam_sgd"](W0, n_samples=3, n_epochs=1000, lr=1e-3, log_every=10**9)
tot = time.perf_counter() - t0
print(f"Adam-SGD (instrumented): {n} updates in {tot:.1f} s; objective and gradient {g['TGRAD'][0]:.1f} s "
      f"({100 * g['TGRAD'][0] / tot:.1f}%), update and overhead {100 * (1 - g['TGRAD'][0] / tot):.1f}%")
print("  same solution as notebook 01: mean", np.round(w[0], 4), "sd", np.round(np.exp(w[1]), 4))

# 2. Laplace correlation of the Antoine constants (notebook 07, reference model) -----------------------
import jax

src = cells("07_VLE_VI_PCML.ipynb")
g = {}
exec(src[0], g)
exec(src[1], g)
s6 = src[2]
exec(s6[:s6.index("w_h = fit(")], g)
P = 2
w_o = g["fit"]("oracle", g["residual_oracle"], np.concatenate([np.zeros(P), -3 * np.ones(P)]), P, None)
res = lambda z: jax.numpy.concatenate([((g["curves"](g["lg_true"], g["A_REF"] + z, g["X_J"], g["PT_J"]) - g["Y_J"])
                                        / g["SIG_J"]).ravel(), z / g["ALPHA"]])
J = np.asarray(jax.jacfwd(res)(jax.numpy.asarray(w_o[:P])))
C = np.linalg.inv(J.T @ J)
sd = np.sqrt(np.diag(C))
print(f"VLE reference model: Laplace correlation of A1 and A2 {C[0, 1] / (sd[0] * sd[1]):+.3f}; "
      f"mean-field VI sd {np.round(np.exp(w_o[P:]), 5)} vs Laplace marginal sd {np.round(sd, 5)} "
      f"(ratio {np.round(np.exp(w_o[P:]) / sd, 2)})")
