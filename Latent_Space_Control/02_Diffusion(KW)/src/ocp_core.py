"""Solve optimal control problems for trained Koopman ROMs using direct multiple shooting.

The calling script supplies the initial state, control bounds and cost functions.
The checkpoint supplies the encoder, decoder, latent dynamics and scalers.
"""

from __future__ import annotations

# --- Imports and runtime setup ---
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from src.tf_runtime import configure_tensorflow_env

configure_tensorflow_env()  # Apply the project runtime settings before importing TensorFlow.
import tensorflow as tf
import cyipopt

from src.model import KoopmanModel, dtype_f
from src.utils import get_scaler_affine, load_rom

REPO_ROOT = Path(__file__).resolve().parents[1]


# --- Input normalization ---
def _coerce_vector(value, dim: int, name: str) -> np.ndarray:
    """Broadcast a scalar or validate one value per channel."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(dim, arr)
    if arr.size != dim:
        raise ValueError(f"{name} requires {dim} values, received {arr.size}.")
    return arr.reshape(-1)


# --- Multiple-shooting problem ---
class ROMCyIpoptProblem:
    """Expose the objective, latent dynamics and their derivatives to IPOPT.

    The decision vector holds N physical inputs followed by N predicted latent
    states. The encoded initial state z[0] is fixed. Each dynamics constraint
    enforces z[k+1] = f(z[k], u[k]), with u[k] scaled for the ROM.
    """

    def __init__(
        self,
        model: KoopmanModel,
        opts: dict,
        z0: np.ndarray,
        horizon: int,
        u_lb: np.ndarray,
        u_ub: np.ndarray,
        u_init: np.ndarray,
        u_prev: np.ndarray | None,
        scalerX,
        scalerU,
        stage_cost_fn,
        terminal_cost_fn=None,
        w_du: float = 0.0,
    ):
        # Read the dimensions from the checkpoint and bind the cost callbacks.
        self.N = int(horizon)
        self.n_u = int(opts["n_u"])
        self.n_z = int(opts["n_z"])
        self.z0 = np.asarray(z0, dtype=np.float64).reshape(self.n_z)
        self.decoder = model.decoder
        self.stage_cost_fn = stage_cost_fn
        self.terminal_cost_fn = terminal_cost_fn
        self.w_du = float(w_du)
        self.u_prev = None if u_prev is None else tf.reshape(tf.constant(u_prev, dtype_f), (1, self.n_u))

        # Cache the affine transforms for control scaling and state decoding.
        self.scale_x, scale_u = opts["scale"]
        self.u_scale, self.u_offset = get_scaler_affine(self.n_u, scalerU if scale_u else None)
        if self.scale_x:
            scale, offset = get_scaler_affine(int(opts["n_x"]), scalerX)
            self.x_scale = tf.constant(scale, dtype_f)
            self.x_offset = tf.constant(offset, dtype_f)

        # The latent model has a diagonal state term, a linear input term and
        # optional bilinear state-input couplings.
        self.wx = np.asarray(model.ssmLayer.wx.numpy(), dtype=np.float64).reshape(self.n_z)
        self.wu = np.asarray(model.ssmLayer.wu.numpy(), dtype=np.float64)
        if self.wu.shape != (self.n_u, self.n_z):
            raise ValueError(f"Unexpected input matrix shape: {self.wu.shape}")
        self.bilinear = bool(opts["bilinear"])
        self.wux = np.asarray(model.ssmLayer.wux.numpy(), dtype=np.float64) if self.bilinear else None

        # Repeat the physical control bounds over the horizon. Zero lower and
        # upper bounds on each dynamics residual enforce equality constraints.
        self.num_u = self.N * self.n_u
        self.n_con = self.N * self.n_z
        self.n_var = self.num_u + self.n_con
        u_lb = np.asarray(u_lb, dtype=np.float64).reshape(self.n_u)
        u_ub = np.asarray(u_ub, dtype=np.float64).reshape(self.n_u)
        self.lb = np.concatenate((np.tile(u_lb, self.N), np.full(self.n_con, -1e20)))
        self.ub = np.concatenate((np.tile(u_ub, self.N), np.full(self.n_con, 1e20)))
        self.cl = np.zeros(self.n_con)
        self.cu = np.zeros(self.n_con)
        initial_control = np.clip(np.reshape(u_init, self.n_u), u_lb, u_ub)
        self.w0 = self._build_initial_guess(initial_control)

        self._build_jacobian()
        self._cache_w = None
        self._evaluate_tf = tf.function(self._objective_and_gradient, autograph=False)

    # --- Initial guess and dynamics residuals ---
    def _build_initial_guess(self, u):
        """Roll out the constant initial input using a single transition operator."""
        u_scaled = u * self.u_scale + self.u_offset
        forcing = u_scaled @ self.wu
        if self.bilinear:
            transition = np.diag(self.wx) + np.einsum("i,ijl->jl", u_scaled, self.wux)
        else:
            transition = self.wx
        advance = np.matmul if self.bilinear else np.multiply
        z = self.z0
        trajectory = np.empty((self.N, self.n_z))
        for k in range(self.N):
            z = advance(transition, z) + forcing
            trajectory[k] = z
        return np.concatenate((np.tile(u, self.N), trajectory.ravel()))

    def _unpack(self, w):
        """Recover the physical controls and the latent trajectory including z[0]."""
        w = np.asarray(w, dtype=np.float64)
        u = w[:self.num_u].reshape(self.N, self.n_u)
        tail = w[self.num_u:].reshape(self.N, self.n_z)
        return u, np.vstack((self.z0, tail))

    def constraints(self, w):
        """Evaluate the difference between each decision state and its ROM prediction."""
        u, z = self._unpack(w)
        scaled = u * self.u_scale + self.u_offset
        prediction = z[:-1] * self.wx + scaled @ self.wu
        if self.bilinear:
            prediction += np.einsum("ki,ijl,kl->kj", scaled, self.wux, z[:-1])
        return (z[1:] - prediction).ravel()

    # --- Sparse derivatives of the dynamics ---
    def _jacobian_blocks(self, entries):
        """View row-major sparse entries for the first interval and the remaining ones."""
        first_width = self.n_u + 1  # z[0] is fixed.
        remaining_width = first_width + (self.n_z if self.bilinear else 1)
        split = self.n_z * first_width
        first = entries[:split].reshape(self.n_z, first_width)
        remaining = entries[split:].reshape(self.N - 1, self.n_z, remaining_width)
        return first, remaining

    def _build_jacobian(self):
        """Write the sparse pattern and constant derivatives directly in IPOPT order."""
        n_u, n_z = self.n_u, self.n_z
        states = np.arange(n_z, dtype=np.int32)
        inputs = np.arange(n_u, dtype=np.int32)
        steps = np.arange(1, self.N, dtype=np.int32)
        rows = np.arange(self.n_con, dtype=np.int32)
        row_width = np.full(self.n_con, n_u + 1 + (n_z if self.bilinear else 1), dtype=np.int32)
        row_width[:n_z] = n_u + 1
        self.jac_rows = np.repeat(rows, row_width)
        self.jac_cols = np.empty_like(self.jac_rows)
        first, rest = self._jacobian_blocks(self.jac_cols)

        # Each row lists u[k], the variable components of z[k], then z[k+1].
        first[:, :n_u] = inputs
        first[:, -1] = self.num_u + states
        rest[:, :, :n_u] = (steps[:, None] * n_u + inputs)[:, None, :]
        previous = self.num_u + (steps[:, None] - 1) * n_z + states
        if self.bilinear:
            rest[:, :, n_u:-1] = previous[:, None, :]
        else:
            rest[:, :, n_u] = previous
        rest[:, :, -1] = previous + n_z

        self._jac_base = np.ones(self.jac_rows.size)
        first, rest = self._jacobian_blocks(self._jac_base)
        first[:, :n_u] = -self.wu.T * self.u_scale
        rest[:, :, :n_u] = first[:, :n_u]
        if self.bilinear:
            rest[:, :, n_u:-1] = 0.0
            rest[:, states, n_u + states] = -self.wx
        else:
            rest[:, :, n_u] = -self.wx

    def jacobianstructure(self):
        return self.jac_rows, self.jac_cols

    def jacobian(self, w):
        """Return derivatives in row order, updating only the bilinear terms."""
        if not self.bilinear:
            return self._jac_base
        u, z = self._unpack(w)
        values = self._jac_base.copy()
        first, rest = self._jacobian_blocks(values)
        du = np.einsum("ijl,kl->kji", self.wux, z[:-1]) * self.u_scale
        first[:, :self.n_u] -= du[0]
        rest[:, :, :self.n_u] -= du[1:]
        scaled = u[1:] * self.u_scale + self.u_offset
        rest[:, :, self.n_u:-1] -= np.einsum("ki,ijl->kjl", scaled, self.wux)
        return values

    # --- Physical cost and automatic differentiation ---
    def _objective_and_gradient(self, w, vectorize=True):
        """Differentiate the cost with respect to the decision vector."""
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(w)
            u = tf.reshape(w[:self.num_u], (self.N, self.n_u))
            z = tf.reshape(w[self.num_u:], (self.N, self.n_z))
            # Evaluate the callbacks in physical units.
            x = self.decoder(z)
            if self.scale_x:
                x = (x - self.x_offset) / self.x_scale

            # Pair each applied input with the decoded state at the end of its interval.
            def stage(pair):
                return tf.reduce_sum(tf.cast(self.stage_cost_fn(*pair), dtype_f))

            if vectorize:
                cost = tf.reduce_sum(tf.vectorized_map(stage, (x, u)))
            else:
                cost = tf.add_n([stage((x[k], u[k])) for k in range(self.N)])
            if self.terminal_cost_fn is not None:
                cost += tf.reduce_sum(tf.cast(self.terminal_cost_fn(x[-1]), dtype_f))
            if self.w_du > 0 and (self.N > 1 or self.u_prev is not None):
                # Include the first input change when a previous input is supplied.
                controls = u if self.u_prev is None else tf.concat((self.u_prev, u), axis=0)
                cost += self.w_du * tf.reduce_sum(tf.square(controls[1:] - controls[:-1]))
        grad = tape.gradient(cost, w)
        if grad is None:
            raise RuntimeError("TensorFlow could not differentiate the objective.")
        return cost, grad

    # --- IPOPT objective and gradient callbacks ---
    def _evaluate_objective_cache(self, w):
        """Share one cost and gradient evaluation when IPOPT reuses an iterate."""
        if self._cache_w is None or not np.array_equal(w, self._cache_w):
            point = tf.convert_to_tensor(w, dtype_f)
            if self._cache_w is None:
                # Compile the batched cost and its gradient on the first call.
                # Eager-only user callbacks can still be differentiated one stage at a time.
                try:
                    self._evaluate_tf = self._evaluate_tf.get_concrete_function(point)
                except (TypeError, ValueError, AttributeError, NotImplementedError, tf.errors.OpError):
                    self._evaluate_tf = lambda v: self._objective_and_gradient(v, vectorize=False)
            cost, grad = self._evaluate_tf(point)
            self._cache_obj = float(cost.numpy())
            self._cache_grad = grad.numpy().astype(np.float64)
            self._cache_w = np.array(w, copy=True)
        return self._cache_obj, self._cache_grad

    def objective(self, w):
        return self._evaluate_objective_cache(w)[0]

    def gradient(self, w):
        return self._evaluate_objective_cache(w)[1]


# --- IPOPT configuration and solve ---
def solve_with_cyipopt(problem: ROMCyIpoptProblem, solver_settings: dict | None = None):
    """Run IPOPT from the initial guess and return the solution and solver diagnostics."""
    nlp = cyipopt.Problem(
        n=problem.n_var, m=problem.n_con, problem_obj=problem,
        lb=problem.lb, ub=problem.ub, cl=problem.cl, cu=problem.cu,
    )
    settings = {
        "tol": 1e-6, "max_iter": 500, "print_level": 5,
        "mu_strategy": "adaptive", "hessian_approximation": "limited-memory",
        **(solver_settings or {}),
    }
    # IPOPT can reuse the equality Jacobian for linear latent dynamics.
    settings["jac_c_constant"] = "no" if problem.bilinear else "yes"
    settings["tol"] = float(settings["tol"])
    settings["max_iter"] = int(settings["max_iter"])
    settings["print_level"] = int(settings["print_level"])
    for name, value in settings.items():
        nlp.add_option(name, value)

    wall_start = perf_counter()
    cpu_start = process_time()
    w_opt, info = nlp.solve(problem.w0)
    info = dict(info)
    info["total_seconds_ipopt"] = perf_counter() - wall_start
    info["cpu_seconds_ipopt"] = process_time() - cpu_start
    if info.get("status") not in (0, 1):
        raise RuntimeError(f"IPOPT failed to converge: {info.get('status_msg')}")
    return w_opt, info


# --- Solution decoding ---
def decode_physical_trajectory(model: KoopmanModel, z_full: np.ndarray, opts: dict, scalerX):
    """Decode a latent sequence and undo the state scaling used in training."""
    x = model.decoder(tf.constant(z_full, dtype_f)).numpy().astype(np.float64)
    return scalerX.inverse_transform(x) if opts["scale"][0] and scalerX is not None else x


# --- Public OCP entry point ---
def optimize(ocp_settings, solver_settings, stage_cost_fn, terminal_cost_fn=None, checkpoint=None):
    """Load the trained ROM and solve with costs defined in physical units.

    The stage callback receives the state at the end of the interval and the
    input applied during that interval. The optional terminal callback receives
    only the final state.
    """
    if stage_cost_fn is None:
        raise ValueError("stage_cost_fn is required.")
    # Validate the case settings against the dimensions of the trained model.
    model, opts, scalerX, scalerU, ckpt = load_rom(REPO_ROOT, checkpoint=checkpoint)
    n_u = int(opts["n_u"])
    x0 = _coerce_vector(ocp_settings["x0"], int(opts["n_x"]), "x0").reshape(1, -1)
    horizon = int(ocp_settings["horizon"])
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    u_lb = _coerce_vector(ocp_settings["u_min"], n_u, "u_min")
    u_ub = _coerce_vector(ocp_settings["u_max"], n_u, "u_max")
    if np.any(u_lb > u_ub):
        raise ValueError("u_min must be less than or equal to u_max.")
    u_init = _coerce_vector(ocp_settings.get("u_init", 0.0), n_u, "u_init")
    u_prev = ocp_settings.get("u_prev")
    if u_prev is not None:
        u_prev = _coerce_vector(u_prev, n_u, "u_prev")

    # Encode the initial physical state once and fix it in the shooting problem.
    x0_model = scalerX.transform(x0) if opts["scale"][0] and scalerX is not None else x0
    z0 = model.encoder(tf.constant(x0_model, dtype_f)).numpy().reshape(-1)
    problem = ROMCyIpoptProblem(
        model=model,
        opts=opts,
        z0=z0,
        horizon=horizon,
        u_lb=u_lb,
        u_ub=u_ub,
        u_init=u_init,
        u_prev=u_prev,
        scalerX=scalerX,
        scalerU=scalerU,
        stage_cost_fn=stage_cost_fn,
        terminal_cost_fn=terminal_cost_fn,
        w_du=ocp_settings.get("w_du", 0.0),
    )
    w_opt, info = solve_with_cyipopt(problem, solver_settings)
    u_opt, z_full = problem._unpack(w_opt)
    x_opt = decode_physical_trajectory(model, z_full, opts, scalerX)
    # Return the supplied initial state exactly, without decoder reconstruction error.
    x_opt[0] = x0[0]
    return {
        "info": info,
        "z0": z0,
        "u_opt_phys": u_opt,
        "z_opt": z_full,
        "x_opt_phys": x_opt,
        "checkpoint_used": str(ckpt),
    }
