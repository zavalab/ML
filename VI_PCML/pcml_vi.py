"""Shared VI machinery of the PCML case studies: SAA objective, TR-SAA with Gauss-Newton curvature, audit."""
import time
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
SEED_BANK, SEED_AUDIT, SEED_PRED = 42, 928374, 2027
CHUNK = 8   # samples per JAX call (memory control only)


def nn_init(key, sizes):
    params = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, sub = jax.random.split(key)
        W = jax.random.normal(sub, (m, n))/np.sqrt(m) if i < len(sizes) - 2 else jnp.zeros((m, n))
        params.append((W, jnp.zeros(n)))
    return params


def make_blocks(residual):
    """Jitted functions giving (residuals, Jacobians) and residuals only, for a block of samples."""
    with_jac = jax.jit(jax.vmap(lambda w, e: (residual(w, e), jax.jacfwd(residual)(w, e)), in_axes=(None, 0)))
    values = jax.jit(jax.vmap(residual, in_axes=(None, 0)))
    return with_jac, values


class SAAObjective:
    """F_K(w) = mean_k 0.5||e_k(w)||^2 + 0.5||phi||^2/alpha_ml^2 - sum(s), with w = (mu, s, phi)."""

    def __init__(self, E, blocks, P, alpha_ml):
        self.E, (self.with_jac, self.values) = np.asarray(E), blocks
        self.P, self.alpha_ml = P, alpha_ml
        self._w, self.n_fg, self.n_f = None, 0, 0

    def _batches(self):
        for i in range(0, len(self.E), CHUNK):
            yield jnp.asarray(self.E[i:i + CHUNK])

    def _extra(self, w):
        P = self.P
        f, g, h = -np.sum(w[P:2*P]), np.zeros_like(w), np.zeros_like(w)
        g[P:2*P] = -1.0
        if self.alpha_ml is not None and w.size > 2*P:
            phi = w[2*P:]
            f += 0.5*np.sum(phi**2)/self.alpha_ml**2
            g[2*P:] = phi/self.alpha_ml**2
            h[2*P:] = 1.0/self.alpha_ml**2
        return f, g, h

    def evaluate(self, w):
        w = np.asarray(w, float)
        if self._w is not None and np.array_equal(w, self._w):
            return self._cache
        K = len(self.E)
        f, g, H = 0.0, np.zeros_like(w), np.zeros((w.size, w.size))
        for Eb in self._batches():
            R, J = map(np.asarray, self.with_jac(jnp.asarray(w), Eb))
            if not (np.all(np.isfinite(R)) and np.all(np.isfinite(J))):
                raise FloatingPointError("nonfinite residual or Jacobian at an accepted point")
            f += 0.5*np.sum(R**2)/K
            g += np.einsum("km,kmn->n", R, J)/K
            H += np.einsum("kmi,kmj->ij", J, J)/K
        fe, ge, he = self._extra(w)
        self.n_fg += 1
        self._w, self._cache = w.copy(), (f + fe, g + ge, H + np.diag(he))
        return self._cache

    def fun(self, w):
        w = np.asarray(w, float)
        if self._w is not None and np.array_equal(w, self._w):
            return self._cache[0]
        f = 0.0
        for Eb in self._batches():
            R = np.asarray(self.values(jnp.asarray(w), Eb))
            if not np.all(np.isfinite(R)):
                return np.inf          # failed model solve: the trust region rejects the step
            f += 0.5*np.sum(R**2)/len(self.E)
        self.n_f += 1
        return f + self._extra(w)[0]

    def jac(self, w):
        return self.evaluate(w)[1]

    def hess(self, w):
        return self.evaluate(w)[2]

    def sample_values(self, w):
        out = [0.5*np.sum(np.asarray(self.values(jnp.asarray(w), Eb))**2, axis=1) for Eb in self._batches()]
        return np.concatenate(out) + self._extra(np.asarray(w, float))[0]


def run_tr_saa(w0, P, blocks, alpha_ml, sizes=(8, 32, 128), maxiter=200, tol=1e-4, label=""):
    """Sequential SAA with nested banks and warm starts; trust region with Gauss-Newton curvature."""
    bank = np.random.default_rng(SEED_BANK).normal(size=(max(sizes), P))
    w, stages, iterations, t0 = np.asarray(w0, float).copy(), [], 0, time.perf_counter()
    for stage, K in enumerate(sizes):
        obj = SAAObjective(bank[:K], blocks, P, alpha_ml)
        gtol = tol if stage == len(sizes) - 1 else max(tol, 1e-3)
        res = minimize(obj.fun, w, jac=obj.jac, hess=obj.hess, method="trust-exact",
                       options={"maxiter": maxiter, "gtol": gtol, "initial_trust_radius": 0.1, "max_trust_radius": 10.0})
        w, iterations = res.x, iterations + int(res.nit)
        gmax = float(np.abs(obj.jac(w)).max())
        stages.append(dict(K=K, iterations=int(res.nit), objective=float(res.fun), max_abs_gradient=gmax, message=str(res.message)))
        print(f"  stage K = {K:3d}: {res.nit:3d} iterations, objective {res.fun:10.3f}, max|gradient| {gmax:.1e} [{res.message}]", flush=True)
    out = dict(w=w, stages=stages, iterations=iterations, seconds=time.perf_counter() - t0)
    print(f"TR-SAA ({label}): {iterations} iterations, {out['seconds']:.1f} s", flush=True)
    return out


def audit(blocks, w, P, alpha_ml, n=512):
    vals = SAAObjective(np.random.default_rng(SEED_AUDIT).normal(size=(n, P)), blocks, P, alpha_ml).sample_values(w)
    return float(vals.mean()), float(vals.std(ddof=1)/np.sqrt(n))
