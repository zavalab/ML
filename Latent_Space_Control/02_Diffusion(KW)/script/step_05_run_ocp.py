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
OCP_SOLUTIONS_DIRNAME = "ocp_solutions"

# Leave CHECKPOINTS empty to use the most recent checkpoint in ckpt/.
CHECKPOINTS = (
    "ckpt/ckpt_0803_161301_ep8805.weights.h5",  # n_z = 5
    "ckpt/ckpt_0803_161355_ep3267.weights.h5",  # n_z = 10
    "ckpt/ckpt_0803_161454_ep7889.weights.h5",  # n_z = 20
    "ckpt/ckpt_0802_203025_ep4106.weights.h5",  # n_z = 25
    "ckpt/ckpt_0802_062551_ep9860.weights.h5",  # n_z = 30
    "ckpt/ckpt_0801_161621_ep9807.weights.h5",  # n_z = 32
    "ckpt/ckpt_0801_021327_ep9789.weights.h5",  # n_z = 34
    "ckpt/ckpt_0731_114638_ep9693.weights.h5",  # n_z = 36
    "ckpt/ckpt_0730_205133_ep9985.weights.h5",  # n_z = 38
    "ckpt/ckpt_0730_062518_ep9631.weights.h5",  # n_z = 40
)

# Discrete sampling interval and final time of the OCP.
DT = 1
T_FINAL = 16
N_STEPS = compute_num_steps(T_FINAL, DT)

# Control bounds, initial guess, and optional previous input.
U_MIN = -4.5
U_MAX = 4.5
U_INIT = 0
U_PREV = None

# Cost weights.
W_TRACK = DT / T_FINAL
W_TERM = 1.0
W_U = 1e-5
W_DU = 1e-5


# --- Experiment inputs ---
def load_reference_patch() -> np.ndarray:
    """Load the reference state for the interior patch."""
    ref_path = REPO_ROOT / OCP_SOLUTIONS_DIRNAME / "reference_state.npz"
    if not ref_path.exists():
        raise FileNotFoundError(
            f"Reference state file not found: {ref_path}. "
            "Run script/step_04_generate_reference_state.py first."
        )

    with np.load(ref_path, allow_pickle=False) as payload:
        if "x_ref_patch" not in payload:
            raise KeyError(f"The file {ref_path} does not contain 'x_ref_patch'.")
        x_ref_patch = np.asarray(payload["x_ref_patch"], dtype=np.float32)

    return x_ref_patch.reshape(-1)


def resolve_checkpoints() -> list[Path]:
    if not CHECKPOINTS:
        return [choose_checkpoint(REPO_ROOT)]

    return [choose_checkpoint(REPO_ROOT, checkpoint) for checkpoint in CHECKPOINTS]


# --- OCP settings and costs ---
# Match DT to the trained ROM sampling interval and choose T_FINAL as an
# integer multiple of DT. Each control interval advances the ROM by one step.
def build_ocp_settings(x0: np.ndarray) -> dict:
    return {
        "dt": DT,
        "horizon": N_STEPS,  # Number of control intervals, T_FINAL / DT.
        "x0": x0.tolist(),  # Initial physical state of the interior patch, set to zero in main.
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
        "max_iter": 200,  # Maximum number of IPOPT iterations.
        "tol": 1e-6,  # Desired convergence tolerance for IPOPT.
        "print_level": 5,  # IPOPT console verbosity, including iteration progress.
    }


def build_stage_cost(x_ref_tf: tf.Tensor):
    # Bind the physical reference loaded for the interior patch. At each
    # predicted step, average the squared error across all patch components.
    # W_TRACK = 1 / N_STEPS averages tracking over the horizon.
    # W_U weights the mean squared magnitude of the physical control inputs.
    def stage_cost(x, u) -> tf.Tensor:
        return (
            W_TRACK * tf.reduce_mean((x - x_ref_tf) ** 2)
            + W_U * tf.reduce_mean(u ** 2)
        )

    return stage_cost


def build_terminal_cost(x_ref_tf: tf.Tensor):
    # W_TERM adds a separate mean squared tracking penalty at the final
    # predicted state using the same patch reference.
    def terminal_cost(xN) -> tf.Tensor:
        return W_TERM * tf.reduce_mean((xN - x_ref_tf) ** 2)

    return terminal_cost


# --- Solution export ---
def save_results(result: dict, n_z: int, architecture: tuple[int, ...], output_name: str) -> None:
    """Save the optimal trajectories and solver results."""
    out_dir = REPO_ROOT / OCP_SOLUTIONS_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / output_name
    np.savez(
        out_path,
        z0=np.asarray(result["z0"], dtype=np.float64),
        u_opt_phys=np.asarray(result["u_opt_phys"], dtype=np.float64),
        z_opt=np.asarray(result["z_opt"], dtype=np.float64),
        x_opt_phys=np.asarray(result["x_opt_phys"], dtype=np.float64),
        status=np.asarray(result["info"].get("status")),
        status_msg=np.asarray(result["info"].get("status_msg")),
        total_seconds_ipopt=np.asarray(
            result["info"]["total_seconds_ipopt"], dtype=np.float64
        ),
        n_z=np.asarray(n_z, dtype=np.int64),
        encoder_nodes=np.asarray(architecture, dtype=np.int64),
        checkpoint_used=np.asarray(result["checkpoint_used"]),
    )


# --- Script entry point ---
def main() -> None:
    x_ref = load_reference_patch()
    checkpoints = resolve_checkpoints()
    x_ref_tf = tf.constant(x_ref, dtype=tf.float32)
    ocp_settings = build_ocp_settings(np.zeros_like(x_ref))
    solver_settings = build_solver_settings()
    stage_cost = build_stage_cost(x_ref_tf)
    terminal_cost = build_terminal_cost(x_ref_tf)

    checkpoint_rows = []
    for checkpoint_path in checkpoints:
        with redirect_stdout(StringIO()):
            result = optimize(
                ocp_settings=ocp_settings,
                solver_settings=solver_settings,
                stage_cost_fn=stage_cost,
                terminal_cost_fn=terminal_cost,
                checkpoint=checkpoint_path,
            )

        checkpoint_used = Path(result["checkpoint_used"])
        opts, _ = load_options(checkpoint_used)
        n_z = int(opts["n_z"])
        architecture = tuple(int(layer["nodes"]) for layer in opts["encoder"]["layers"])
        checkpoint_name = checkpoint_used.name.removesuffix(".weights.h5")
        save_results(result, n_z, architecture, f"ocp_result_{checkpoint_name}.npz")

        checkpoint_rows.append((checkpoint_used, n_z, architecture))

    print_checkpoint_summary("OCP Optimization", checkpoint_rows, REPO_ROOT)


if __name__ == "__main__":
    main()
