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
from matplotlib.ticker import MultipleLocator

from script.step_01_generate_data import KSESystem
from src.utils import compute_num_steps, load_rom, print_checkpoint_summary, rollout_model


# --- Simulation settings ---

# Leave CHECKPOINT empty to use the most recent checkpoint in ckpt/.
CHECKPOINT = "ckpt/ckpt_0819_185357_ep2879.weights.h5"
TS_FOM = 0.25
TS_ROM = 0.25
DT_CONTROL = 0.25
T_FINAL = 0.25 * 40
CONTROL_MIN = -1
CONTROL_MAX = 1
CONTROL_SEED = 30
IC_TS = 0.05
IC_WARMUP_STEPS = 200000
IC_RANDOM_AMPLITUDE = 1.0
IC_SEED = 0

N_FOM_STEPS = compute_num_steps(T_FINAL, TS_FOM)
N_ROM_STEPS = compute_num_steps(T_FINAL, TS_ROM)
CONTROL_HOLD_FOM = compute_num_steps(DT_CONTROL, TS_FOM)
CONTROL_HOLD_ROM = compute_num_steps(DT_CONTROL, TS_ROM)
N_CONTROL_STEPS = compute_num_steps(T_FINAL, DT_CONTROL)


# --- Figure settings ---

TEX_BIN = Path("/Library/TeX/texbin")
if TEX_BIN.is_dir() and str(TEX_BIN) not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = f"{TEX_BIN}{os.pathsep}{os.environ.get('PATH', '')}"

PLOT_STYLE = {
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
ERROR_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "muted_error",
    ("#496A73", "#F2F2F0", "#7A4D55"),
    N=256,
)


# --- Control and full-order simulation ---


def build_initial_condition(fom: KSESystem) -> np.ndarray:
    """Generate a reproducible initial condition on the FOM attractor."""
    rng = np.random.default_rng(IC_SEED)
    x0_random = fom.random_initial_condition(
        amplitude=IC_RANDOM_AMPLITUDE,
        rng=rng,
    )
    return fom.warmup(
        x0_random,
        warmup_steps=IC_WARMUP_STEPS,
        ts=IC_TS,
    )


def build_control_blocks(n_control_steps: int, n_u: int) -> np.ndarray:
    """Generate piecewise-constant random controls for the KSE."""
    if n_control_steps < 1:
        raise ValueError("N_CONTROL_STEPS must be at least 1.")
    if CONTROL_MIN > CONTROL_MAX:
        raise ValueError("CONTROL_MIN must be less than or equal to CONTROL_MAX.")

    rng = np.random.default_rng(CONTROL_SEED)
    return rng.uniform(CONTROL_MIN, CONTROL_MAX, size=(n_control_steps, n_u)).astype(np.float32)


def expand_control_blocks(u_blocks: np.ndarray, n_model_steps: int, control_hold: int) -> np.ndarray:
    """Repeat each control block over the corresponding ROM time steps."""
    u = np.repeat(np.asarray(u_blocks, dtype=np.float32), control_hold, axis=0)
    if u.shape[0] != n_model_steps:
        raise ValueError("The expanded control sequence does not match the number of ROM steps.")
    return u


# --- Validation figures ---


def plot_state_comparison(
    x_fom: np.ndarray,
    time_fom: np.ndarray,
    x_rom: np.ndarray,
    time_rom: np.ndarray,
    space_grid: np.ndarray,
    out_path: Path,
) -> None:
    """Save the FOM state, ROM state, and signed error fields as a publication figure."""
    if x_fom.shape[1] != x_rom.shape[1]:
        raise ValueError("The FOM and ROM must have the same spatial dimension.")
    if time_fom[0] < time_rom[0] or time_fom[-1] > time_rom[-1]:
        raise ValueError("The ROM time grid must cover the full FOM time interval.")

    x_rom_on_fom = np.column_stack(
        [np.interp(time_fom, time_rom, x_rom[:, state_idx]) for state_idx in range(x_rom.shape[1])]
    )
    state_error = x_fom - x_rom_on_fom

    state_max = float(max(np.max(np.abs(x_fom)), np.max(np.abs(x_rom))))
    state_limit = max(0.5, 0.5 * np.ceil(state_max / 0.5))
    error_max = float(np.max(np.abs(state_error)))
    error_limit = max(0.2, 0.2 * np.ceil(error_max / 0.2))

    state_fill_levels = np.linspace(-state_limit, state_limit, 31)
    state_contour_levels = np.linspace(-state_limit, state_limit, 9)
    error_fill_levels = np.linspace(-error_limit, error_limit, 31)
    error_contour_levels = np.linspace(-error_limit, error_limit, 9)

    with mpl.rc_context(PLOT_STYLE):
        fig, axs = plt.subplots(3, 1, figsize=(7.5, 6.2), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.12, right=0.97, bottom=0.18, top=0.98, hspace=0.16)

        filled_contours = []
        for ax, label, field, times, fill_levels, line_levels, cmap in zip(
            axs,
            (r"$\bm{x}_{\mathrm{FOM}}$", r"$\bm{x}_{\mathrm{ROM}}$", r"$\bm{e}_{\bm{x}}$"),
            (x_fom, x_rom, state_error),
            (time_fom, time_rom, time_fom),
            (state_fill_levels, state_fill_levels, error_fill_levels),
            (state_contour_levels, state_contour_levels, error_contour_levels),
            ("RdBu_r", "RdBu_r", ERROR_CMAP),
        ):
            filled_contours.append(
                ax.contourf(times, space_grid, field.T, levels=fill_levels, cmap=cmap)
            )
            ax.contour(
                times,
                space_grid,
                field.T,
                levels=line_levels,
                colors="0.15",
                linewidths=0.6,
                linestyles=["dashed" if level < 0.0 else "solid" for level in line_levels],
                alpha=0.6,
            )
            ax.set_ylabel(label, labelpad=8)
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.tick_params(axis="x", which="major", length=4, width=0.8, color="0.25")

        for ax in axs[:-1]:
            ax.tick_params(axis="x", labelbottom=False)
        axs[-1].set_xlim(float(time_fom[0]), float(time_fom[-1]))
        axs[-1].set_xlabel(r"$t$")
        axs[-1].xaxis.set_major_locator(MultipleLocator(1.0))

        state_cbar_ax = fig.add_axes([0.18, 0.045, 0.30, 0.015])
        error_cbar_ax = fig.add_axes([0.59, 0.045, 0.30, 0.015])
        _, state_handle, error_handle = filled_contours
        state_ticks = [-state_limit, 0.0, state_limit]
        error_ticks = [-error_limit, 0.0, error_limit]
        state_cbar = fig.colorbar(
            state_handle,
            cax=state_cbar_ax,
            orientation="horizontal",
            ticks=state_ticks,
        )
        error_cbar = fig.colorbar(
            error_handle,
            cax=error_cbar_ax,
            orientation="horizontal",
            ticks=error_ticks,
        )
        state_cbar.set_ticklabels([rf"${value:.2f}$" for value in state_ticks])
        error_cbar.set_ticklabels([rf"${value:.2f}$" for value in error_ticks])

        for colorbar in (state_cbar, error_cbar):
            colorbar.ax.tick_params(
                which="major",
                length=4,
                width=0.8,
                color="0.25",
                labelsize=11,
            )
            colorbar.outline.set_edgecolor("0.2")
            colorbar.outline.set_linewidth(0.8)

        fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)


def plot_control_trajectory(
    control_blocks: np.ndarray,
    tsim: float,
    out_path: Path,
) -> None:
    """Save the piecewise-constant control inputs as a heatmap."""
    control_blocks = np.asarray(control_blocks, dtype=np.float64)
    vmax = float(np.max(np.abs(control_blocks)))
    if vmax == 0.0:
        vmax = 1.0

    with mpl.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        fig.subplots_adjust(left=0.10, right=0.88, bottom=0.22, top=0.86)

        image = ax.imshow(
            control_blocks.T,
            cmap="coolwarm",
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(0.0, tsim, 0.5, control_blocks.shape[1] + 0.5),
            vmin=-vmax,
            vmax=vmax,
        )
        ax.set_xlabel(r"$t$")
        ax.set_yticks(np.arange(1, control_blocks.shape[1] + 1))
        ax.set_yticklabels([rf"$a_{i}$" for i in range(1, control_blocks.shape[1] + 1)])
        ax.set_title(r"$\bm{a}(t)$", pad=5)
        ax.tick_params(which="major", length=4, width=0.8, color="0.25")

        cbar_ax = fig.add_axes([0.91, 0.22, 0.018, 0.64])
        cbar_ticks = [-vmax, 0.0, vmax]
        cbar = fig.colorbar(image, cax=cbar_ax, ticks=cbar_ticks)
        cbar.set_ticklabels([rf"${value:.2f}$" for value in cbar_ticks])
        cbar.set_label(r"$a$", rotation=0, labelpad=8)
        cbar.ax.tick_params(which="major", length=4, width=0.8, color="0.25", labelsize=11)
        cbar.outline.set_edgecolor("0.2")
        cbar.outline.set_linewidth(0.8)

        fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)


# --- Script entry point ---


def main() -> None:
    # The summary already reports which checkpoint was loaded.
    with redirect_stdout(StringIO()):
        model, opts, scaler_x, scaler_u, ckpt = load_rom(REPO_ROOT, checkpoint=CHECKPOINT or None)
    fom = KSESystem(tsim=T_FINAL)

    if int(opts["n_x"]) != fom.ns or int(opts["n_u"]) != fom.nu:
        raise ValueError(
            "The checkpoint is incompatible with the current FOM: "
            f"checkpoint=(n_x={opts['n_x']}, n_u={opts['n_u']}), "
            f"FOM=(n_x={fom.ns}, n_u={fom.nu})."
        )

    if N_CONTROL_STEPS * CONTROL_HOLD_FOM != N_FOM_STEPS:
        raise ValueError("The control timing is inconsistent with the FOM time grid.")
    if N_CONTROL_STEPS * CONTROL_HOLD_ROM != N_ROM_STEPS:
        raise ValueError("The control timing is inconsistent with the ROM time grid.")

    x0 = build_initial_condition(fom)
    control_blocks = build_control_blocks(N_CONTROL_STEPS, opts["n_u"])
    control_times = np.linspace(0.0, T_FINAL, num=N_CONTROL_STEPS, endpoint=False, dtype=np.float64)
    controls = {"t": control_times, "u": control_blocks.astype(np.float64)}

    time_fom, x_fom, _ = fom.simulateModel(x0, controls, ts=TS_FOM)
    u_traj = expand_control_blocks(control_blocks, N_ROM_STEPS, CONTROL_HOLD_ROM)

    scale_x, scale_u = opts["scale"]
    x0_batch = x0.reshape(1, -1)
    x0_model = scaler_x.transform(x0_batch) if scale_x else x0_batch
    u_model = scaler_u.transform(u_traj) if scale_u else u_traj

    x_model, _ = rollout_model(model, x0_model, u_model)
    x_rom = scaler_x.inverse_transform(x_model) if scale_x else x_model
    x_rom = np.asarray(x_rom, dtype=np.float64)
    time_rom = np.linspace(0.0, T_FINAL, num=N_ROM_STEPS + 1, endpoint=True, dtype=np.float64)
    if x_rom.shape[0] != time_rom.shape[0]:
        raise ValueError("The ROM trajectory does not match the time grid defined by TS_ROM.")

    out_dir = REPO_ROOT / "fig" / "ROM"
    out_dir.mkdir(parents=True, exist_ok=True)
    states_path = out_dir / "states_compare.pdf"
    control_path = out_dir / "control.png"

    plot_state_comparison(x_fom, time_fom, x_rom, time_rom, fom.x, states_path)
    plot_control_trajectory(control_blocks, T_FINAL, control_path)

    architecture = tuple(layer["nodes"] for layer in opts["encoder"]["layers"])
    print_checkpoint_summary("ROM Validation", [(ckpt, opts["n_z"], architecture)], REPO_ROOT)


if __name__ == "__main__":
    main()
