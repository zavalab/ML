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

from script.step_01_generate_data import KSESystem, load_initial_condition
from src.utils import (
    choose_checkpoint,
    compute_num_steps,
    load_options,
    print_checkpoint_summary,
)

# --- Experiment settings ---
# Leave CHECKPOINT empty to use the most recent checkpoint in ckpt/.
CHECKPOINT = "ckpt/ckpt_0819_185357_ep2879.weights.h5"

# Sampling interval of the trained ROM and final time of the OCP.
DT = 0.25
T_FINAL = 10
N_STEPS = compute_num_steps(T_FINAL, DT)

# Stabilize the KSE toward the zero state.
REFERENCE_TYPE = "zero"

# Control bounds match those used to generate the FOM data.
U_MIN = -1
U_MAX = 1
U_INIT = 0.0
U_PREV = None

# Cost weights.
W_TRACK = DT / T_FINAL
W_TERM = 1
W_U = 0
W_DU = 0


# --- OCP settings and costs ---
# Match DT to the trained ROM sampling interval and choose T_FINAL as an
# integer multiple of DT. Each control interval advances the ROM by one step.
def build_ocp_settings(x0: np.ndarray) -> dict:
    return {
        "dt": DT,
        "horizon": N_STEPS,  # Number of control intervals, T_FINAL / DT.
        "x0": x0.tolist(),  # Initial physical field loaded from data/ic_FOM.h5.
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
        "max_iter": 300,  # Maximum number of IPOPT iterations.
        "tol": 1e-6,  # Desired convergence tolerance for IPOPT.
        "print_level": 5,  # IPOPT console verbosity, including iteration progress.
    }


def build_stage_cost(x_ref_tf: tf.Tensor):
    # Bind the zero reference field. At each predicted step, average the
    # squared tracking error across all spatial grid points.
    # W_TRACK = 1 / N_STEPS averages tracking over the horizon.
    # W_U weights the mean squared control magnitude. Set it to zero to
    # omit the control magnitude penalty.
    def stage_cost(x, u) -> tf.Tensor:
        return (
            W_TRACK * tf.reduce_mean((x - x_ref_tf) ** 2)
            + W_U * tf.reduce_mean(u ** 2)
        )

    return stage_cost


def build_terminal_cost(x_ref_tf: tf.Tensor):
    # W_TERM adds a separate mean squared penalty on the final predicted
    # field relative to the zero reference.
    def terminal_cost(xN) -> tf.Tensor:
        return W_TERM * tf.reduce_mean((xN - x_ref_tf) ** 2)

    return terminal_cost


# --- Solution export ---
def save_results(result: dict, output_name: str, x0: np.ndarray, x_ref: np.ndarray) -> None:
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
        x_ref=np.asarray(x_ref, dtype=np.float64),
        reference_type=np.asarray(REFERENCE_TYPE),
        dt=np.asarray(DT, dtype=np.float64),
        t_final=np.asarray(T_FINAL, dtype=np.float64),
        w_track=np.asarray(W_TRACK, dtype=np.float64),
        w_term=np.asarray(W_TERM, dtype=np.float64),
        w_u=np.asarray(W_U, dtype=np.float64),
        w_du=np.asarray(W_DU, dtype=np.float64),
        status=np.asarray(result["info"].get("status")),
        status_msg=np.asarray(result["info"].get("status_msg")),
        checkpoint_used=np.asarray(result["checkpoint_used"]),
    )


# --- Script entry point ---
def main() -> None:
    checkpoint_path = choose_checkpoint(REPO_ROOT, CHECKPOINT or None)
    opts, _ = load_options(checkpoint_path)
    n_x = int(opts["n_x"])
    n_u = int(opts["n_u"])
    n_z = int(opts["n_z"])
    architecture = tuple(int(layer["nodes"]) for layer in opts["encoder"]["layers"])

    fom = KSESystem()
    if n_x != fom.ns or n_u != fom.nu:
        raise ValueError(
            "The checkpoint is incompatible with the current FOM. "
            f"Checkpoint (n_x={n_x}, n_u={n_u}), "
            f"FOM (n_x={fom.ns}, n_u={fom.nu})."
        )

    x0 = load_initial_condition(
        REPO_ROOT / "data" / "ic_FOM.h5", expected_size=n_x
    ).astype(np.float32)
    x_ref = np.zeros(n_x, dtype=np.float32)
    x_ref_tf = tf.constant(x_ref, dtype=tf.float32)

    with redirect_stdout(StringIO()):
        result = optimize(
            ocp_settings=build_ocp_settings(x0),
            solver_settings=build_solver_settings(),
            stage_cost_fn=build_stage_cost(x_ref_tf),
            terminal_cost_fn=build_terminal_cost(x_ref_tf),
            checkpoint=checkpoint_path,
        )

    save_results(result, f"ocp_kse_zero_ref_nz{n_z}.npz", x0=x0, x_ref=x_ref)

    print_checkpoint_summary("OCP Optimization", [(result["checkpoint_used"], n_z, architecture)], REPO_ROOT)


if __name__ == "__main__":
    main()
