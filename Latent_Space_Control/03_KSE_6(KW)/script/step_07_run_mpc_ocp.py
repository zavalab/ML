"""Run closed-loop KSE control with a Koopman predictor and full-order feedback."""

from __future__ import annotations

# --- Imports and project paths ---
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from time import perf_counter, process_time
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# The OCP core configures TensorFlow before importing it.
from src.ocp_core import ROMCyIpoptProblem, decode_physical_trajectory, solve_with_cyipopt
from src.model import dtype_f
import tensorflow as tf

from script.step_01_generate_data import KSESystem, load_initial_condition, plot_control_trajectory
from src.utils import choose_checkpoint, compute_num_steps, load_options, load_rom, print_checkpoint_summary

# --- Experiment settings ---
# Each checkpoint runs a separate MPC experiment from the same initial state.
# Leave CHECKPOINTS empty to use the most recent checkpoint in ckpt/.
CHECKPOINTS = (
    "ckpt/ckpt_0819_090008_ep2684.weights.h5",  # n_z = 20
    "ckpt/ckpt_0819_135649_ep2995.weights.h5",  # n_z = 30
    "ckpt/ckpt_0819_185357_ep2879.weights.h5",  # n_z = 40
)

# Optimize over the prediction horizon and apply the first T_WINDOW of controls.
DT = 0.25
PREDICTION_HORIZON = 2.5
T_WINDOW = 2.5
N_WINDOWS = 12
TS_FOM = 0.25  # Internal step of the full-order simulation.

# Stabilize the physical field toward zero, with bounded actuator amplitudes.
U_MIN = -1
U_MAX = 1
U_INIT = 0
W_TRACK = DT / T_WINDOW  # Spatial mean squared error at each predicted step.
W_TERM = 1               # Additional weight on the final predicted state.
W_U = 1e-3               # Mean squared actuator amplitude.
W_DU = 1e-1/6             # Sum of squared changes across the actuators.
SOLVER_SETTINGS = {"max_iter": 500, "tol": 1e-6, "print_level": 0, "sb": "yes"}


# --- Checkpoint selection and window schedule ---
def resolve_checkpoints() -> list[Path]:
    """Resolve configured checkpoints in order, or select the most recent one."""
    if not CHECKPOINTS:
        return [choose_checkpoint(REPO_ROOT)]
    return [choose_checkpoint(REPO_ROOT, checkpoint) for checkpoint in CHECKPOINTS]


def get_checkpoint_config(checkpoint_path: str | Path) -> tuple[int, int, int, tuple[int, ...]]:
    """Read the model dimensions and encoder widths from the checkpoint options."""
    opts, _ = load_options(checkpoint_path)
    required = ("n_x", "n_u", "n_z")
    missing = [key for key in required if key not in opts]
    if missing:
        raise KeyError(f"Checkpoint {checkpoint_path} is missing required options: {missing}.")
    architecture = tuple(int(layer["nodes"]) for layer in opts["encoder"]["layers"])
    return int(opts["n_x"]), int(opts["n_u"]), int(opts["n_z"]), architecture


def build_window_schedule() -> tuple[int, np.ndarray, np.ndarray]:
    """Validate the prediction and application horizons."""
    prediction_n_steps = compute_num_steps(PREDICTION_HORIZON, DT)
    application_n_steps = compute_num_steps(T_WINDOW, DT)
    if int(N_WINDOWS) != N_WINDOWS or int(N_WINDOWS) < 1:
        raise ValueError("N_WINDOWS must be a positive integer.")
    if application_n_steps > prediction_n_steps:
        raise ValueError("T_WINDOW must be at most PREDICTION_HORIZON.")

    durations = np.full(int(N_WINDOWS), float(T_WINDOW), dtype=np.float64)
    n_steps = np.full(int(N_WINDOWS), application_n_steps, dtype=np.int32)
    return prediction_n_steps, durations, n_steps


# --- Reusable multiple-shooting problem ---
class MPCProblem(ROMCyIpoptProblem):
    """Use the same ROM, objective derivatives and sparse Jacobian across windows."""

    def __init__(self, checkpoint: Path, initial_state: np.ndarray, horizon: int):
        with redirect_stdout(StringIO()):
            self.model, self.opts, self.scaler_x, scaler_u, _ = load_rom(REPO_ROOT, checkpoint=checkpoint)
        n_u = int(self.opts["n_u"])
        lower = self.control_vector(U_MIN, n_u)
        upper = self.control_vector(U_MAX, n_u)
        if np.any(lower > upper):
            raise ValueError("Each lower control bound must be at most its upper bound.")

        super().__init__(
            model=self.model, opts=self.opts, z0=self.encode(initial_state), horizon=horizon,
            u_lb=lower, u_ub=upper, u_init=self.control_vector(U_INIT, n_u), u_prev=None,
            scalerX=self.scaler_x, scalerU=scaler_u, stage_cost_fn=stage_cost,
            terminal_cost_fn=terminal_cost, w_du=W_DU,
        )

    @staticmethod
    def control_vector(value, size: int) -> np.ndarray:
        values = np.asarray(value, dtype=np.float64)
        return np.full(size, values.item()) if values.ndim == 0 else values.reshape(size)

    def encode(self, state: np.ndarray) -> np.ndarray:
        physical = np.asarray(state, dtype=np.float64).reshape(1, -1)
        scaled = self.scaler_x.transform(physical) if self.opts["scale"][0] else physical
        return self.model.encoder(tf.constant(scaled, dtype_f)).numpy().ravel().astype(np.float64)

    def update_feedback(self, z0: np.ndarray, previous_control: np.ndarray) -> None:
        # The preceding applied control enters the first slew penalty from window two.
        # A variable lets subsequent windows update its value inside the traced graph.
        previous = previous_control.reshape(1, self.n_u)
        if self.u_prev is None:
            self.u_prev = tf.Variable(previous, dtype=dtype_f, trainable=False)
            self._feedback_cost = tf.function(self._objective_and_gradient, autograph=False)
        else:
            self.u_prev.assign(previous)

        self.z0 = z0
        guess = np.clip(previous_control, self.lb[:self.n_u], self.ub[:self.n_u])
        self.w0 = self._build_initial_guess(guess)
        # An identical iterate may now have a different cost. The base callback
        # requests the concrete function on its first evaluation after a reset.
        self._cache_w = None
        self._evaluate_tf = self._feedback_cost

    def solve_window(self, state: np.ndarray, previous_control: np.ndarray | None, steps: int):
        if previous_control is not None:
            self.update_feedback(self.encode(state), previous_control)
        solution, info = solve_with_cyipopt(self, SOLVER_SETTINGS)
        controls, latent = self._unpack(solution)

        # Decode only the applied prefix and keep the measured initial state.
        latent = latent[:steps + 1]
        predicted = decode_physical_trajectory(self.model, latent, self.opts, self.scaler_x)
        predicted[0] = state
        return controls[:steps], latent, predicted, info


def stage_cost(state, control):
    return W_TRACK * tf.reduce_mean(state ** 2) + W_U * tf.reduce_mean(control ** 2)


def terminal_cost(state):
    return W_TERM * tf.reduce_mean(state ** 2)


# --- Window diagnostics ---
class WindowSummary(NamedTuple):
    # Keep the column names used in existing solution files.
    window: int
    t_ini: float
    t_fin: float
    status: int
    obj_val: float
    rmse_fom_final: float
    u_abs_max: float
    du_rms: float
    wall_seconds_ipopt: float
    cpu_seconds_ipopt: float
    wall_seconds_window: float
    cpu_seconds_window: float


def control_delta_rms(controls: np.ndarray, previous: np.ndarray | None) -> float:
    if previous is not None:
        controls = np.vstack((previous, controls))
    delta = np.diff(controls, axis=0)
    return float(np.sqrt(np.mean(delta ** 2))) if delta.size else 0.0


def print_mpc_table_header() -> None:
    header = (
        f"{'win':>4}  {'start':>8}  {'end':>8}  {'status':>6}  "
        f"{'objective':>12}  {'final FOM RMSE':>16}  {'|u|max':>10}  {'du_rms':>10}  "
        f"{'wall_s':>10}  {'cpu_s':>10}"
    )
    print(header)
    print("-" * len(header))


def print_mpc_table_row(row: WindowSummary) -> None:
    print(
        f"{row.window:4d}  {row.t_ini:8.2f}  {row.t_fin:8.2f}  {row.status:6d}  "
        f"{row.obj_val:12.4e}  {row.rmse_fom_final:16.6e}  {row.u_abs_max:10.4e}  "
        f"{row.du_rms:10.4e}  {row.wall_seconds_ipopt:10.4f}  {row.cpu_seconds_ipopt:10.4f}"
    )


# --- Diagnostic figures ---
def plot_state_comparison(
    x_fom: np.ndarray,
    time_fom: np.ndarray,
    x_rom: np.ndarray,
    time_rom: np.ndarray,
    space_grid: np.ndarray,
    out_path: Path,
) -> None:
    """Compare the measured FOM trajectory with the ROM prediction."""
    vmax = float(max(np.max(np.abs(x_fom)), np.max(np.abs(x_rom)), 1e-12))
    fill_levels = np.linspace(-vmax, vmax, 31)
    contour_levels = np.linspace(-vmax, vmax, 9)

    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True, sharey=True)
    for ax, title, x_history, time_grid in zip(
        axs,
        ("FOM under MPC control", "ROM prediction"),
        (x_fom, x_rom),
        (time_fom, time_rom),
    ):
        image_handle = ax.contourf(
            time_grid,
            space_grid,
            x_history.T,
            levels=fill_levels,
            cmap="RdBu_r",
        )
        ax.contour(
            time_grid,
            space_grid,
            x_history.T,
            levels=contour_levels,
            colors="k",
            linewidths=0.8,
            alpha=0.65,
        )
        ax.set_title(title)
        ax.set_ylabel("x")

    axs[-1].set_xlabel("Time")
    cbar = fig.colorbar(image_handle, ax=axs, pad=0.02, ticks=[-vmax, 0.0, vmax])
    cbar.set_label(r"$u$", rotation=0, labelpad=10)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rmse_with_control(
    x_fom: np.ndarray,
    time_fom: np.ndarray,
    x_rom: np.ndarray,
    time_rom: np.ndarray,
    x_ref: np.ndarray,
    u_traj: np.ndarray,
    dt: float,
    out_path: Path,
) -> None:
    """Plot tracking error and actuator amplitudes."""
    x_ref = np.asarray(x_ref, dtype=np.float64).reshape(1, -1)
    u_traj = np.asarray(u_traj, dtype=np.float64)

    fom_rmse = np.sqrt(np.mean(np.square(x_fom - x_ref), axis=1))
    rom_rmse = np.sqrt(np.mean(np.square(x_rom - x_ref), axis=1))
    time_u = np.arange(u_traj.shape[0] + 1, dtype=np.float64) * dt
    u_step = np.vstack([u_traj, u_traj[-1:]])

    fig, (ax_rmse, ax_u) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.2]},
    )

    ax_rmse.plot(time_fom, fom_rmse, label="FOM", linewidth=1.8)
    ax_rmse.plot(time_rom, rom_rmse, label="ROM", linewidth=1.8, linestyle="--")
    ax_rmse.set_ylabel("RMSE")
    ax_rmse.set_title("Tracking RMSE against the zero reference")
    ax_rmse.grid(True, alpha=0.3)
    ax_rmse.legend()

    for channel_idx in range(u_step.shape[1]):
        ax_u.step(
            time_u,
            u_step[:, channel_idx],
            where="post",
            linewidth=1.4,
            label=rf"$a_{channel_idx + 1}$",
        )
    ax_u.axhline(0.0, color="k", linewidth=0.9, alpha=0.45)
    ax_u.set_xlabel("Time")
    ax_u.set_ylabel("Control")
    ax_u.set_title("Optimal control profiles")
    ax_u.grid(True, alpha=0.3)
    ax_u.legend(ncol=min(4, u_step.shape[1]), loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_latent_trajectory(z_traj: np.ndarray, dt: float, out_path: Path) -> None:
    """Plot the latent trajectory across MPC windows."""
    time_z = np.arange(z_traj.shape[0], dtype=np.float64) * dt

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time_z, z_traj, linewidth=0.9, alpha=0.65)
    ax.set_xlabel("Time")
    ax.set_ylabel("z")
    ax.set_title("MPC latent trajectory")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_final_state_profile(
    x0: np.ndarray,
    x_fom_final: np.ndarray,
    x_rom_final: np.ndarray,
    x_ref: np.ndarray,
    space_grid: np.ndarray,
    actuator_positions: np.ndarray,
    out_path: Path,
) -> None:
    """Compare the initial, final and reference state profiles."""
    x0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    x_fom_final = np.asarray(x_fom_final, dtype=np.float64).reshape(-1)
    x_rom_final = np.asarray(x_rom_final, dtype=np.float64).reshape(-1)
    x_ref = np.asarray(x_ref, dtype=np.float64).reshape(-1)
    rmse_fom = float(np.sqrt(np.mean(np.square(x_fom_final - x_ref))))
    rmse_rom = float(np.sqrt(np.mean(np.square(x_rom_final - x_ref))))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(space_grid, x0, linewidth=1.4, alpha=0.75, label="Initial")
    ax.plot(space_grid, x_fom_final, linewidth=2.0, label="Final FOM state")
    ax.plot(space_grid, x_rom_final, linewidth=2.0, linestyle="--", label="Final ROM state")
    ax.plot(space_grid, x_ref, color="k", linewidth=1.2, linestyle=":", label="Reference")

    y_min, y_max = ax.get_ylim()
    y_span = y_max - y_min
    label_y = y_max - 0.04 * y_span if y_span > 0.0 else y_max
    for actuator_idx, actuator_x in enumerate(np.asarray(actuator_positions, dtype=np.float64), start=1):
        ax.axvline(actuator_x, color="0.35", linestyle=":", linewidth=1.0, alpha=0.65)
        ax.text(
            actuator_x,
            label_y,
            f"a{actuator_idx}",
            ha="center",
            va="top",
            fontsize=9,
            color="0.25",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 1.5},
        )
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel("x")
    ax.set_ylabel("u(x)")
    ax.set_title(f"Final MPC state | RMSE: FOM={rmse_fom:.2e}, ROM={rmse_rom:.2e}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_figures(
    fom: KSESystem,
    x_fom_total: np.ndarray,
    time_fom_total: np.ndarray,
    x_rom_total: np.ndarray,
    time_rom_total: np.ndarray,
    z_total: np.ndarray,
    u_total: np.ndarray,
    x_ref: np.ndarray,
    x0_original: np.ndarray,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    states_path = out_dir / "states_compare_mpc_ocp.png"
    norm_path = out_dir / "state_norm_mpc_ocp.png"
    control_path = out_dir / "control_mpc_ocp.png"
    latent_path = out_dir / "latent_z_mpc_ocp.png"
    final_state_path = out_dir / "final_state_profile_mpc_ocp.png"

    plot_state_comparison(x_fom_total, time_fom_total, x_rom_total, time_rom_total, fom.x, states_path)
    plot_rmse_with_control(x_fom_total, time_fom_total, x_rom_total, time_rom_total, x_ref, u_total, DT, norm_path)
    plot_control_trajectory(u_total, u_total.shape[0] * DT, control_path)
    plot_latent_trajectory(z_total, DT, latent_path)
    actuator_positions = fom.x[np.argmax(fom.B, axis=0)]
    plot_final_state_profile(
        x0_original,
        x_fom_total[-1],
        x_rom_total[-1],
        x_ref,
        fom.x,
        actuator_positions,
        final_state_path,
    )


# --- Solution export ---
def save_results(payload: dict, run_label: str) -> None:
    """Save the full MPC trajectory in ocp_solutions/."""
    out_dir = REPO_ROOT / "ocp_solutions"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"ocp_kse_zero_ref_mpc_{run_label}.npz"
    np.savez(out_path, **payload)


def join_state_windows(windows: np.ndarray) -> np.ndarray:
    """Keep the preceding window's final prediction at each shared boundary."""
    tail = windows[:, 1:].reshape(-1, windows.shape[-1])
    return np.concatenate((windows[0, :1], tail))


# --- Closed-loop MPC for one checkpoint ---
def run_mpc(
    checkpoint_path: Path,
    n_z: int,
    architecture: tuple[int, ...],
    x0_original: np.ndarray,
    run_label: str,
    fom: KSESystem,
) -> None:
    prediction_n_steps, window_durations, window_n_steps = build_window_schedule()
    n_windows = window_durations.size
    applied_steps = int(window_n_steps[0])
    fom_steps = compute_num_steps(T_WINDOW, TS_FOM)
    control_times = np.arange(applied_steps) * DT
    total_t_final = float(np.sum(window_durations))
    x_ref = np.zeros(fom.ns, dtype=np.float32)

    u_windows = np.empty((n_windows, applied_steps, fom.nu))
    z_windows = np.empty((n_windows, applied_steps + 1, n_z))
    x_rom_windows = np.empty((n_windows, applied_steps + 1, fom.ns))
    x_fom_windows = np.empty((n_windows, fom_steps + 1, fom.ns))
    x0_windows = np.empty((n_windows, fom.ns), dtype=np.float32)
    table_rows = []
    status_msg_per_window = []
    x0_current = x0_original
    previous_control = None

    print(f"\nMPC checkpoint: {checkpoint_path.name} (n_z={n_z})")
    print_mpc_table_header()
    mpc_wall_start = perf_counter()
    mpc_cpu_start = process_time()
    # Include checkpoint loading and graph setup in the first window's timing.
    problem = MPCProblem(checkpoint_path, x0_original, prediction_n_steps)
    for i in range(n_windows):
        window_wall_start = perf_counter() if i else mpc_wall_start
        window_cpu_start = process_time() if i else mpc_cpu_start
        u_window, z_window, x_rom, info = problem.solve_window(x0_current, previous_control, applied_steps)
        local_time, x_fom, _ = fom.simulateModel(
            x0_current, {"t": control_times, "u": u_window}, ts=TS_FOM
        )

        u_windows[i] = u_window
        z_windows[i] = z_window
        x_rom_windows[i] = x_rom
        x_fom_windows[i] = x_fom
        x0_windows[i] = x0_current
        message = info["status_msg"]
        if isinstance(message, bytes):
            message = message.decode(errors="replace")
        status_msg_per_window.append(str(message))
        du_rms = control_delta_rms(u_window, previous_control)
        x0_current = x_fom[-1].astype(np.float32)
        previous_control = u_window[-1]
        row = WindowSummary(
            window=i + 1,
            t_ini=i * T_WINDOW,
            t_fin=(i + 1) * T_WINDOW,
            status=int(info["status"]),
            obj_val=float(info["obj_val"]),
            rmse_fom_final=float(np.sqrt(np.mean((x_fom[-1] - x_ref) ** 2))),
            u_abs_max=float(np.max(np.abs(u_window))),
            du_rms=du_rms,
            wall_seconds_ipopt=info["total_seconds_ipopt"],
            cpu_seconds_ipopt=info["cpu_seconds_ipopt"],
            wall_seconds_window=perf_counter() - window_wall_start,
            cpu_seconds_window=process_time() - window_cpu_start,
        )
        table_rows.append(row)
        print_mpc_table_row(row)

    total_wall_seconds_mpc = perf_counter() - mpc_wall_start
    total_cpu_seconds_mpc = process_time() - mpc_cpu_start

    # --- Assemble trajectories and export solver diagnostics ---
    u_total = u_windows.reshape(-1, fom.nu)
    x_rom_total = join_state_windows(x_rom_windows)
    x_fom_total = join_state_windows(x_fom_windows)
    z_total = join_state_windows(z_windows)
    starts = np.arange(n_windows)[:, None] * T_WINDOW
    time_rom_total = np.r_[0.0, (starts + np.arange(1, applied_steps + 1) * DT).ravel()]
    time_fom_total = np.r_[0.0, (starts + local_time[1:]).ravel()]
    time_control = np.arange(u_total.shape[0]) * DT
    wall_seconds_per_window = np.array([r.wall_seconds_ipopt for r in table_rows])
    cpu_seconds_per_window = np.array([r.cpu_seconds_ipopt for r in table_rows])
    wall_seconds_mpc_per_window = np.array([r.wall_seconds_window for r in table_rows])
    cpu_seconds_mpc_per_window = np.array([r.cpu_seconds_window for r in table_rows])

    payload = {
        "u_opt_phys": u_total,
        "x_opt_phys": x_rom_total,
        "z_opt": z_total,
        "x0": np.asarray(x0_original, dtype=np.float64),
        "x_rom_phys": x_rom_total,
        "x_fom_phys": x_fom_total,
        "time_rom": time_rom_total,
        "time_fom": time_fom_total,
        "time_control": time_control,
        "u_windows": u_windows,
        "z_windows": z_windows,
        "x_rom_windows": x_rom_windows,
        "x_fom_windows": x_fom_windows,
        "x0_windows": x0_windows,
        "x0_original": np.asarray(x0_original, dtype=np.float64),
        "x_ref": np.asarray(x_ref, dtype=np.float64),
        "reference_type": np.asarray("zero"),
        "dt": np.asarray(DT, dtype=np.float64),
        "ts_fom": np.asarray(TS_FOM, dtype=np.float64),
        "prediction_horizon": np.asarray(PREDICTION_HORIZON, dtype=np.float64),
        "prediction_n_steps": np.asarray(prediction_n_steps, dtype=np.int32),
        "window_durations": window_durations,
        "window_n_steps": window_n_steps,
        "window_step_offsets": np.concatenate(
            [np.zeros(1, dtype=np.int32), np.cumsum(window_n_steps, dtype=np.int32)]
        ),
        "total_t_final": np.asarray(total_t_final, dtype=np.float64),
        "n_windows": np.asarray(n_windows, dtype=np.int32),
        "w_track": np.asarray(W_TRACK, dtype=np.float64),
        "w_term": np.asarray(W_TERM, dtype=np.float64),
        "w_u": np.asarray(W_U, dtype=np.float64),
        "w_du": np.asarray(W_DU, dtype=np.float64),
        "status_per_window": np.asarray([r.status for r in table_rows], dtype=np.int32),
        "status_msg_per_window": np.asarray(status_msg_per_window),
        "wall_seconds_ipopt_per_window": wall_seconds_per_window,
        "cpu_seconds_ipopt_per_window": cpu_seconds_per_window,
        "total_seconds_ipopt": np.sum(wall_seconds_per_window),
        "cpu_seconds_ipopt": np.sum(cpu_seconds_per_window),
        "mean_seconds_ipopt": np.mean(wall_seconds_per_window),
        "mean_cpu_seconds_ipopt": np.mean(cpu_seconds_per_window),
        "std_seconds_ipopt": np.std(wall_seconds_per_window),
        "std_cpu_seconds_ipopt": np.std(cpu_seconds_per_window),
        "wall_seconds_mpc_per_window": wall_seconds_mpc_per_window,
        "cpu_seconds_mpc_per_window": cpu_seconds_mpc_per_window,
        "total_wall_seconds_mpc": np.asarray(total_wall_seconds_mpc, dtype=np.float64),
        "total_cpu_seconds_mpc": np.asarray(total_cpu_seconds_mpc, dtype=np.float64),
        "mean_wall_seconds_mpc": np.mean(wall_seconds_mpc_per_window),
        "mean_cpu_seconds_mpc": np.mean(cpu_seconds_mpc_per_window),
        "std_wall_seconds_mpc": np.std(wall_seconds_mpc_per_window),
        "std_cpu_seconds_mpc": np.std(cpu_seconds_mpc_per_window),
        "window_summary": np.asarray(table_rows, dtype=np.float64),
        "window_summary_columns": np.asarray(WindowSummary._fields),
        "checkpoint_used": np.asarray(str(checkpoint_path)),
        "n_z": np.asarray(n_z, dtype=np.int64),
        "encoder_nodes": np.asarray(architecture, dtype=np.int64),
    }
    save_results(payload, run_label)
    save_figures(
        fom,
        x_fom_total,
        time_fom_total,
        x_rom_total,
        time_rom_total,
        z_total,
        u_total,
        x_ref,
        x0_original,
        out_dir=REPO_ROOT / "fig" / "MPC_OCP" / run_label,
    )


# --- Script entry point ---
def main() -> None:
    fom = KSESystem(tsim=T_WINDOW)
    checkpoint_rows = []
    for checkpoint_path in resolve_checkpoints():
        n_x, n_u, n_z, architecture = get_checkpoint_config(checkpoint_path)
        if (n_x, n_u) != (fom.ns, fom.nu):
            raise ValueError(
                f"Checkpoint {checkpoint_path} has dimensions (n_x={n_x}, n_u={n_u}). "
                f"The FOM requires (n_x={fom.ns}, n_u={fom.nu})."
            )
        checkpoint_rows.append((checkpoint_path, n_z, architecture))

    # Keep the file names used by step 09 when there is one model per dimension.
    # Include the checkpoint name when multiple models share the same dimension.
    dimension_counts = Counter(n_z for _, n_z, _ in checkpoint_rows)
    run_labels = [
        f"nz{n_z}" if dimension_counts[n_z] == 1
        else f"nz{n_z}_{checkpoint_path.name.removesuffix('.weights.h5')}"
        for checkpoint_path, n_z, _ in checkpoint_rows
    ]
    if len(set(run_labels)) != len(run_labels):
        raise ValueError("Checkpoints with the same latent dimension must have unique file names.")

    x0_original = load_initial_condition(REPO_ROOT / "data" / "ic_FOM.h5", fom.ns).astype(np.float32)
    for (checkpoint_path, n_z, architecture), run_label in zip(checkpoint_rows, run_labels):
        run_mpc(checkpoint_path, n_z, architecture, x0_original, run_label, fom)
    print_checkpoint_summary("KSE MPC Optimization", checkpoint_rows, REPO_ROOT)


if __name__ == "__main__":
    main()
