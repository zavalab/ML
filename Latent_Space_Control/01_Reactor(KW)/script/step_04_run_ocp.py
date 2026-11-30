from __future__ import annotations

# --- Imports and project paths ---
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

# Import the OCP core first so it configures the TensorFlow runtime.
from src.ocp_core import optimize
import tensorflow as tf

from src.utils import (
    choose_checkpoint,
    compute_num_steps,
    load_options,
    print_checkpoint_summary,
)

# --- Experiment settings ---
# Leave CHECKPOINT empty to use the most recent checkpoint in ckpt/.
CHECKPOINT = "ckpt/ckpt_0702_173613_ep9587.weights.h5"

# Discrete sampling interval and final time of the OCP.
DT = 1 / 60
T_FINAL = 1
N_STEPS = compute_num_steps(T_FINAL, DT)

# Initial state and concentration reference in physical units.
X0 = [1.22, 438]
CA_REF = 0.95

# Control bounds, initial guess, and optional previous input.
U_MIN = -2000.0
U_MAX = 10000.0
U_INIT = 8800.0
U_PREV = None

# Cost weights.
W_TRACK = DT / T_FINAL
W_TERM = 1
W_CA = 1
W_U = 1e-12
W_DU = 1e-8


# --- OCP settings and costs ---
# Match DT to the trained ROM sampling interval and choose T_FINAL as an
# integer multiple of DT. Each control interval advances the ROM by one step.
def build_ocp_settings(x0: np.ndarray) -> dict:
    return {
        "dt": DT,
        "horizon": N_STEPS,  # Number of control intervals, T_FINAL / DT.
        "x0": x0.tolist(),  # Initial concentration and temperature in physical units.
        "u_min": U_MIN,  # Lower control bound in physical units.
        "u_max": U_MAX,  # Upper control bound in physical units.
        "u_init": U_INIT,  # Initial control guess repeated over the horizon.
        # Supply the last applied control to penalize the jump to the first input.
        # Use None to penalize changes only between inputs within the horizon.
        "u_prev": U_PREV,
        "w_du": W_DU,  # Weight on squared control changes. Use zero to disable it.
    }


def build_solver_settings() -> dict:
    return {
        "max_iter": 100,  # Maximum number of IPOPT iterations.
        "tol": 1e-6,  # Desired convergence tolerance for IPOPT.
        "print_level": 5,  # IPOPT console verbosity, including iteration progress.
    }


def stage_cost(x, u) -> tf.Tensor:
    # W_CA weights the squared concentration error at each predicted step.
    # W_TRACK = 1 / N_STEPS averages that error over the horizon.
    # W_U penalizes the squared heat input u[0] in physical units.
    return W_TRACK * W_CA * (x[0] - CA_REF) ** 2 + W_U * u[0] ** 2


def terminal_cost(xN) -> tf.Tensor:
    # W_TERM weights the additional concentration penalty at the final step.
    return W_TERM * W_CA * (xN[0] - CA_REF) ** 2


# --- Solution export ---
def save_results(result: dict, output_name: str, x0: np.ndarray) -> None:
    """Save the optimal trajectories and solver results."""
    out_dir = REPO_ROOT / "ocp_solutions"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / output_name
    np.savez(
        out_path,
        z0=np.asarray(result["z0"], dtype=np.float64),
        u_opt_phys=np.asarray(result["u_opt_phys"], dtype=np.float64),
        z_opt=np.asarray(result["z_opt"], dtype=np.float64),
        x_opt_phys=np.asarray(result["x_opt_phys"], dtype=np.float64),
        x0=np.asarray(x0, dtype=np.float64),
        dt=np.asarray(DT, dtype=np.float64),
        t_final=np.asarray(T_FINAL, dtype=np.float64),
        n_steps=np.asarray(N_STEPS, dtype=np.int64),
        ca_ref=np.asarray(CA_REF, dtype=np.float64),
        u_min=np.asarray(U_MIN, dtype=np.float64),
        u_max=np.asarray(U_MAX, dtype=np.float64),
        u_init=np.asarray(U_INIT, dtype=np.float64),
        u_prev=np.asarray(np.nan if U_PREV is None else U_PREV, dtype=np.float64),
        w_track=np.asarray(W_TRACK, dtype=np.float64),
        w_term=np.asarray(W_TERM, dtype=np.float64),
        w_ca=np.asarray(W_CA, dtype=np.float64),
        w_u=np.asarray(W_U, dtype=np.float64),
        w_du=np.asarray(W_DU, dtype=np.float64),
        status=np.asarray(result["info"].get("status")),
        status_msg=np.asarray(result["info"].get("status_msg")),
        obj_val=np.asarray(result["info"].get("obj_val", np.nan), dtype=np.float64),
        total_seconds_ipopt=np.asarray(result["info"]["total_seconds_ipopt"], dtype=np.float64),
        cpu_seconds_ipopt=np.asarray(result["info"]["cpu_seconds_ipopt"], dtype=np.float64),
        checkpoint_used=np.asarray(result["checkpoint_used"]),
    )


# --- Script entry point ---
def main() -> None:
    checkpoint_path = choose_checkpoint(REPO_ROOT, CHECKPOINT or None)
    opts, _ = load_options(checkpoint_path)
    n_x = int(opts["n_x"])
    n_z = int(opts["n_z"])
    architecture = tuple(int(layer["nodes"]) for layer in opts["encoder"]["layers"])

    x0 = np.asarray(X0, dtype=np.float32).reshape(-1)
    if x0.size != n_x:
        raise ValueError(f"X0 must contain {n_x} values. Received {x0.size}.")

    with redirect_stdout(StringIO()):
        result = optimize(
            ocp_settings=build_ocp_settings(x0),
            solver_settings=build_solver_settings(),
            stage_cost_fn=stage_cost,
            terminal_cost_fn=terminal_cost,
            checkpoint=checkpoint_path,
        )
    save_results(result, f"ocp_reactor_nz{n_z}.npz", x0=x0)

    print_checkpoint_summary("OCP Optimization", [(result["checkpoint_used"], n_z, architecture)], REPO_ROOT)


if __name__ == "__main__":
    main()
