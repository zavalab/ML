from __future__ import annotations

# --- Imports and project paths ---

import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import ImageGrid

from script.step_01_generate_data import DiffusionSystem, control_to_patch_field
from src.utils import compute_num_steps, load_rom, print_checkpoint_summary, rollout_model

# Make MacTeX available when running from an editor or non-login shell.
TEX_BIN = Path("/Library/TeX/texbin")
if TEX_BIN.is_dir() and str(TEX_BIN) not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = f"{TEX_BIN}{os.pathsep}{os.environ.get('PATH', '')}"


# --- Simulation settings ---

# Leave CHECKPOINT empty to use the most recently modified file in ckpt/.
CHECKPOINT = "ckpt/ckpt_0730_062518_ep9631.weights.h5"
DT_MODEL = 1.0
DT_CONTROL = 10.0
T_FINAL = 100.0

N_MODEL_STEPS = compute_num_steps(T_FINAL, DT_MODEL)
CONTROL_HOLD = compute_num_steps(DT_CONTROL, DT_MODEL)
N_CONTROL_STEPS = compute_num_steps(T_FINAL, DT_CONTROL)

CONTROL_SEED = 2


# --- Figure settings ---

PATCH_SHAPE = (50, 50)
N_SNAPSHOTS = 10
TEMPERATURE_SCALE = 10.0
TEMPERATURE_OFFSET_C = 20.0
STATE_COLOR_LIMIT = 0.32
STATE_COLOR_TICKS = (-0.32, -0.16, 0.0, 0.16, 0.32)
CONTROL_SNAPSHOT_ROWS = 4
CONTROL_SNAPSHOT_COLS = 5
N_CONTROL_SNAPSHOTS = CONTROL_SNAPSHOT_ROWS * CONTROL_SNAPSHOT_COLS

STATE_PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Computer Modern Roman"],
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{bm}",
    "axes.edgecolor": "0.2",
    "axes.linewidth": 0.8,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
}


# --- Control and full-order simulation ---


def build_u_traj(n_model_steps: int, n_control_steps: int, control_hold: int, n_u: int) -> np.ndarray:
    """Draw discrete actuator levels and repeat them on the model time grid."""
    if n_control_steps < 1:
        raise ValueError("N_CONTROL_STEPS must be at least 1.")

    rng = np.random.default_rng(CONTROL_SEED)
    u_blocks = rng.integers(1, 11, size=(n_control_steps, n_u)).astype(np.float32) - 5.5
    u = np.repeat(u_blocks, control_hold, axis=0)
    if u.shape[0] != n_model_steps:
        raise ValueError("The expanded control sequence does not match N_MODEL_STEPS.")
    return u


def simulate_fom(
    diffusion: DiffusionSystem,
    x0: np.ndarray,
    u_traj: np.ndarray,
    dt: float,
    n_x: int,
) -> np.ndarray:
    """Simulate the FOM with the same initial state and control as the ROM."""
    t_u = np.linspace(0.0, diffusion.tsim, num=u_traj.shape[0], endpoint=False, dtype=np.float32)
    controls = {"t": t_u, "u": u_traj.astype(np.float64)}
    _, x_fom, _ = diffusion.simulateModel(x0.ravel(), controls, ts=dt)
    return np.asarray(x_fom[:, :n_x], dtype=np.float32)


# --- Validation figures ---


def _build_snapshot_indices(length: int, count: int) -> np.ndarray:
    if length < 1:
        raise ValueError("The trajectory must contain at least one sample.")
    return np.linspace(0, length - 1, num=count, dtype=int)


def plot_state_comparison(
    x_traj: np.ndarray,
    x_fom: np.ndarray,
    dt: float,
    out_path: Path,
) -> None:
    """Save paired temperature snapshots from the FOM and ROM."""
    n_compare = min(x_traj.shape[0], x_fom.shape[0])
    if n_compare < 2:
        raise ValueError("At least two state snapshots are required to skip the initial snapshot.")

    snapshot_indices = _build_snapshot_indices(n_compare, N_SNAPSHOTS + 1)[1:]
    snapshot_times = snapshot_indices * dt
    state_vmin = TEMPERATURE_OFFSET_C - TEMPERATURE_SCALE * STATE_COLOR_LIMIT
    state_vmax = TEMPERATURE_OFFSET_C + TEMPERATURE_SCALE * STATE_COLOR_LIMIT
    state_temperature_ticks = tuple(
        TEMPERATURE_OFFSET_C + TEMPERATURE_SCALE * value for value in STATE_COLOR_TICKS
    )

    with mpl.rc_context(STATE_PLOT_STYLE):
        fig_x = plt.figure(figsize=(7.5, 6.2))
        fig_x.subplots_adjust(
            left=0.05,
            right=0.95,
            bottom=0.12,
            top=0.95,
            hspace=0.16,
        )
        # Pair a FOM row and a ROM row in each subplot grid.
        grids = [
            ImageGrid(
                fig_x,
                subplot,
                nrows_ncols=(2, 5),
                axes_pad=(0.08, 0.08),
                share_all=True,
                label_mode="all",
                aspect=True,
            )
            for subplot in (211, 212)
        ]
        axs_x = np.asarray([ax for grid in grids for ax in grid], dtype=object).reshape(4, 5)
        image_options = {
            "cmap": "inferno",
            "origin": "lower",
            "vmin": state_vmin,
            "vmax": state_vmax,
        }

        for block in range(2):
            block_indices = snapshot_indices[block * 5:(block + 1) * 5]
            block_times = snapshot_times[block * 5:(block + 1) * 5]
            fom_row = 2 * block
            rom_row = fom_row + 1

            for col, (idx, time_value) in enumerate(zip(block_indices, block_times)):
                fom_field = (
                    TEMPERATURE_SCALE * x_fom[idx].reshape(PATCH_SHAPE) + TEMPERATURE_OFFSET_C
                )
                rom_field = (
                    TEMPERATURE_SCALE * x_traj[idx].reshape(PATCH_SHAPE) + TEMPERATURE_OFFSET_C
                )
                time_label = rf"$t={time_value:.0f}\,\mathrm{{s}}$"

                fom_ax = axs_x[fom_row, col]
                rom_ax = axs_x[rom_row, col]
                fom_ax.imshow(fom_field, **image_options)
                rom_ax.imshow(rom_field, **image_options)
                fom_ax.set_title(time_label, pad=4)
                for ax in (fom_ax, rom_ax):
                    ax.set_xticks([])
                    ax.set_yticks([])

                if col == 0:
                    fom_ax.set_ylabel(r"$\bm{x}_{\mathrm{FOM}}$", labelpad=7)
                    rom_ax.set_ylabel(r"$\bm{x}_{\mathrm{ROM}}$", labelpad=7)

        cbar_ax = fig_x.add_axes([0.196, 0.035, 0.608, 0.018])
        colorbar = fig_x.colorbar(axs_x[0, 0].images[0], cax=cbar_ax, orientation="horizontal")
        colorbar.set_ticks(state_temperature_ticks)
        colorbar.set_ticklabels(
            [r"$%.1f\,^\circ\mathrm{C}$" % value for value in state_temperature_ticks]
        )
        colorbar.ax.tick_params(
            which="major",
            length=4,
            width=0.8,
            color="0.25",
            labelsize=11,
        )
        colorbar.outline.set_edgecolor("0.2")
        colorbar.outline.set_linewidth(0.8)

        fig_x.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig_x)


def plot_latent_trajectory(z_traj: np.ndarray, dt: float, out_path: Path) -> None:
    """Save all latent coordinates on a common time axis."""
    t_z = np.arange(z_traj.shape[0]) * dt
    fig_z, ax_z = plt.subplots(figsize=(12, 6))
    for i in range(z_traj.shape[1]):
        ax_z.plot(t_z, z_traj[:, i], linewidth=1.0, alpha=0.8)
    ax_z.set_xlabel("Time")
    ax_z.set_ylabel("Value")
    ax_z.set_title("Latent trajectory z(t)")
    ax_z.grid(True, alpha=0.3)
    fig_z.tight_layout()
    fig_z.savefig(out_path, dpi=150)
    plt.close(fig_z)


def plot_control_snapshots(
    diffusion: DiffusionSystem,
    u_traj: np.ndarray,
    dt: float,
    out_path: Path,
) -> None:
    """Save actuator snapshots on the spatial patch."""
    snapshot_indices = _build_snapshot_indices(u_traj.shape[0], N_CONTROL_SNAPSHOTS)
    snapshot_times = snapshot_indices * dt
    fig_u, axs_u = plt.subplots(
        CONTROL_SNAPSHOT_ROWS, CONTROL_SNAPSHOT_COLS, figsize=(18, 14), squeeze=False
    )
    control_vmin = float(np.min(u_traj))
    control_vmax = float(np.max(u_traj))
    control_cmap = plt.get_cmap("coolwarm").copy()
    control_cmap.set_bad(color="white")

    for ax, idx, time_value in zip(axs_u.flat, snapshot_indices, snapshot_times):
        control_field = control_to_patch_field(diffusion, u_traj[idx])
        ax.set_facecolor("white")
        ax.imshow(
            control_field,
            cmap=control_cmap,
            origin="lower",
            vmin=control_vmin,
            vmax=control_vmax,
        )
        ax.set_title(f"u(t={time_value:.0f})")
        ax.set_xticks([])
        ax.set_yticks([])

    fig_u.suptitle("Control snapshots")
    fig_u.tight_layout(rect=(0.0, 0.0, 0.92, 0.97))
    cbar_u_ax = fig_u.add_axes([0.94, 0.15, 0.015, 0.7])
    fig_u.colorbar(axs_u[0, 0].images[0], cax=cbar_u_ax)
    fig_u.savefig(out_path, dpi=150)
    plt.close(fig_u)


# --- Script entry point ---


def main() -> None:
    checkpoint = CHECKPOINT or None
    if checkpoint is not None:
        checkpoint_path = Path(checkpoint).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = REPO_ROOT / checkpoint_path
        if not checkpoint_path.exists():
            print(f"Configured checkpoint not found: {checkpoint_path}")
            print("Using the most recent checkpoint instead.")
            checkpoint = None

    # The summary already reports which checkpoint was loaded.
    with redirect_stdout(StringIO()):
        model, opts, scalerX, scalerU, ckpt = load_rom(REPO_ROOT, checkpoint=checkpoint)
    diffusion = DiffusionSystem(tsim=float(N_MODEL_STEPS * DT_MODEL))

    x0 = np.zeros((1, opts["n_x"]), dtype=np.float32)

    if N_CONTROL_STEPS * CONTROL_HOLD != N_MODEL_STEPS:
        raise ValueError("The control timing is inconsistent with the model time grid.")

    u_traj = build_u_traj(N_MODEL_STEPS, N_CONTROL_STEPS, CONTROL_HOLD, opts["n_u"])

    scale_x, scale_u = opts["scale"]
    x0_model = scalerX.transform(x0) if scale_x else x0
    u_model = scalerU.transform(u_traj) if scale_u else u_traj

    x_model, z_traj = rollout_model(model, x0_model, u_model)
    x_traj = scalerX.inverse_transform(x_model) if scale_x else x_model

    x_fom = simulate_fom(diffusion, x0, u_traj, DT_MODEL, opts["n_x"])

    out_dir = REPO_ROOT / "fig" / "ROM"
    out_dir.mkdir(parents=True, exist_ok=True)
    states_path = out_dir / "states_compare_koopman_fom.pdf"
    z_path = out_dir / "latent_z_fixed.png"
    u_path = out_dir / "control_u.png"

    plot_state_comparison(x_traj, x_fom, DT_MODEL, states_path)
    plot_latent_trajectory(z_traj, DT_MODEL, z_path)
    plot_control_snapshots(diffusion, u_traj, DT_MODEL, u_path)

    architecture = tuple(layer["nodes"] for layer in opts["encoder"]["layers"])
    print_checkpoint_summary("ROM Validation", [(ckpt, opts["n_z"], architecture)], REPO_ROOT)


if __name__ == "__main__":
    main()
