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
from matplotlib.ticker import MultipleLocator
import numpy as np

from script.step_01_generate_data import Reactor
from src.utils import compute_num_steps, load_rom, print_checkpoint_summary, rollout_model

# Make MacTeX available when running from an editor or non-login shell.
TEX_BIN = Path("/Library/TeX/texbin")
if TEX_BIN.is_dir() and str(TEX_BIN) not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = f"{TEX_BIN}{os.pathsep}{os.environ.get('PATH', '')}"


# --- Simulation settings ---

# Leave CHECKPOINT empty to use the most recently modified file in ckpt/.
CHECKPOINT = "ckpt/ckpt_0702_173613_ep9587.weights.h5"

X0 = [1.22, 438]  # [CA, Tr]
TS_FOM = 1 / 60
TS_ROM = 1 / 60
DT_CONTROL = 15 / 60
T_FINAL = 30

N_FOM_STEPS = compute_num_steps(T_FINAL, TS_FOM)
N_ROM_STEPS = compute_num_steps(T_FINAL, TS_ROM)
CONTROL_HOLD_FOM = compute_num_steps(DT_CONTROL, TS_FOM)
CONTROL_HOLD_ROM = compute_num_steps(DT_CONTROL, TS_ROM)
N_CONTROL_STEPS = compute_num_steps(T_FINAL, DT_CONTROL)

# Draw one random heat input per control interval.
CONTROL_MIN = -2000.0
CONTROL_MAX = 10000.0
CONTROL_SEED = 2

# Keep the FOM feed conditions constant throughout validation.
FOM_CA0 = 4.0
FOM_F = 5.0
FOM_TR0 = 300.0

# --- Control and full-order simulation ---


def build_control_blocks(n_control_steps: int, n_u: int) -> np.ndarray:
    """Draw one heat input per control interval."""
    if n_control_steps < 1:
        raise ValueError("N_CONTROL_STEPS must be at least 1.")
    if CONTROL_MIN > CONTROL_MAX:
        raise ValueError("CONTROL_MIN must be less than or equal to CONTROL_MAX.")

    rng = np.random.default_rng(CONTROL_SEED)
    return rng.uniform(CONTROL_MIN, CONTROL_MAX, size=(n_control_steps, n_u)).astype(np.float32)


def expand_control_blocks(u_blocks: np.ndarray, n_model_steps: int, control_hold: int) -> np.ndarray:
    """Repeat each control block on the model time grid."""
    u = np.repeat(np.asarray(u_blocks, dtype=np.float32), control_hold, axis=0)
    if u.shape[0] != n_model_steps:
        raise ValueError("The expanded control sequence does not match N_MODEL_STEPS.")
    return u


def simulate_fom(
    x0: np.ndarray,
    control_blocks: np.ndarray,
    dt_control: float,
    t_final: float,
    ts_fom: float,
    n_x: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the FOM with the same initial state and control blocks as the ROM."""
    n_control_steps = control_blocks.shape[0]
    if not np.isclose(dt_control * n_control_steps, t_final, rtol=0.0, atol=1e-10):
        raise ValueError("The control blocks must cover exactly T_FINAL.")

    control_times = np.linspace(0.0, t_final, num=n_control_steps, endpoint=False, dtype=np.float32)
    controls = {
        "t": control_times,
        "Q": control_blocks[:, 0],
        "CA0": np.full(n_control_steps, FOM_CA0, dtype=np.float32),
        "F": np.full(n_control_steps, FOM_F, dtype=np.float32),
        "Tr0": np.full(n_control_steps, FOM_TR0, dtype=np.float32),
    }
    reactor = Reactor(tsim=t_final)
    time_fom, x_fom, _ = reactor.simulateModel(x0.ravel().tolist(), controls, ts=ts_fom)
    return np.asarray(time_fom), np.asarray(x_fom[:, :n_x])


# --- Validation figures ---


def rounded_axis_limits(values: np.ndarray, major_tick: float) -> tuple[float, float]:
    """Round finite extrema outward to major tick locations."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0

    lower = np.floor(values.min() / major_tick) * major_tick
    upper = np.ceil(values.max() / major_tick) * major_tick
    if lower == upper:
        lower -= major_tick
        upper += major_tick

    return float(lower), float(upper)


def plot_state_comparison(
    x_fom: np.ndarray,
    time_fom: np.ndarray,
    x_rom: np.ndarray,
    time_rom: np.ndarray,
    out_path: Path,
) -> None:
    """Save the reactor state comparison between the FOM and ROM."""
    n_fom = min(x_fom.shape[0], time_fom.shape[0])
    n_rom = min(x_rom.shape[0], time_rom.shape[0])
    x_fom = np.asarray(x_fom[:n_fom], dtype=np.float64)
    time_fom = np.asarray(time_fom[:n_fom], dtype=np.float64)
    x_rom = np.asarray(x_rom[:n_rom], dtype=np.float64)
    time_rom = np.asarray(time_rom[:n_rom], dtype=np.float64)
    time_values = np.concatenate((time_fom, time_rom))
    time_values = time_values[np.isfinite(time_values)]
    x_limits = (float(np.min(time_values)), float(np.max(time_values))) if time_values.size > 0 else None

    state_labels = (r"$C_{\mathrm{A}}\;[\mathrm{kmol\,m^{-3}}]$", r"$T_{\mathrm{r}}\;[\mathrm{K}]$")
    x_major_ticks = (5.0, 5.0)
    y_major_ticks = (0.2, 10.0)
    plot_style = {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Computer Modern Roman"],
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{bm}",
        "axes.edgecolor": "0.2",
        "axes.linewidth": 0.8,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 12,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
    }

    with mpl.rc_context(plot_style):
        fig, axs = plt.subplots(x_rom.shape[1], 1, figsize=(7.5, 5.2), sharex=True)
        if x_rom.shape[1] == 1:
            axs = [axs]

        for i, ax in enumerate(axs):
            label = state_labels[i] if i < len(state_labels) else rf"$x_{i + 1}$"
            ax.plot(
                time_fom,
                x_fom[:, i],
                color="#5E6F8B",
                linewidth=1.6,
                solid_capstyle="round",
                label=r"$\bm{x}_{\mathrm{FOM}}$",
            )
            ax.plot(
                time_rom,
                x_rom[:, i],
                color="#2B2B2B",
                linestyle=(0, (3, 2)),
                linewidth=1.2,
                solid_capstyle="round",
                label=r"$\bm{x}_{\mathrm{ROM}}$",
            )
            ax.set_ylabel(label, labelpad=10)
            ax.minorticks_on()
            if x_limits is not None:
                ax.set_xlim(*x_limits)
            if i < len(x_major_ticks):
                ax.xaxis.set_major_locator(MultipleLocator(x_major_ticks[i]))
                ax.xaxis.set_minor_locator(MultipleLocator(x_major_ticks[i] / 2.0))
            if i < len(y_major_ticks):
                ax.yaxis.set_major_locator(MultipleLocator(y_major_ticks[i]))
                ax.yaxis.set_minor_locator(MultipleLocator(y_major_ticks[i] / 2.0))
                y_values = np.concatenate((x_rom[:, i], x_fom[:, i]))
                ax.set_ylim(*rounded_axis_limits(y_values, y_major_ticks[i]))

            ax.grid(True, which="major", color="0.86", linewidth=0.8, alpha=0.65)
            ax.grid(True, which="minor", color="0.93", linewidth=0.5, alpha=0.55)
            ax.tick_params(axis="both", which="major", length=5, width=0.8, color="0.25")
            ax.tick_params(axis="both", which="minor", length=3, width=0.6, color="0.35")
            if i == 0:
                ax.legend(loc="upper right", frameon=False, handlelength=2.6)

        axs[-1].set_xlabel(r"$t\;[\mathrm{h}]$", labelpad=8)
        fig.align_ylabels(axs)
        fig.tight_layout(pad=1.0)
        fig.savefig(out_path, bbox_inches="tight", transparent=True)
        plt.close(fig)


def plot_latent_trajectory(z_traj: np.ndarray, dt: float, out_path: Path) -> None:
    """Save the ROM latent trajectory."""
    z_traj = np.asarray(z_traj, dtype=np.float64)
    t_z = np.arange(z_traj.shape[0]) * dt

    fig, axs = plt.subplots(z_traj.shape[1], 1, figsize=(9, 6), sharex=True)
    if z_traj.shape[1] == 1:
        axs = [axs]

    for i, ax in enumerate(axs):
        ax.plot(t_z, z_traj[:, i], linewidth=2)
        ax.set_ylabel(f"z{i + 1}")
        ax.grid(True, alpha=0.3)

    axs[-1].set_xlabel("Time")
    fig.suptitle("Latent trajectory z(t)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_control_trajectory(control_blocks: np.ndarray, tsim: float, out_path: Path) -> None:
    """Save the piecewise-constant heat input used for validation."""
    control_blocks = np.asarray(control_blocks, dtype=np.float64)
    control_times = np.linspace(0.0, tsim, num=control_blocks.shape[0], endpoint=False, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.step(control_times, control_blocks[:, 0], where="post", linewidth=2)
    ax.set_title("Control trajectory u(t) = Q(t)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Q")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --- Script entry point ---


def main() -> None:
    # The summary already reports which checkpoint was loaded.
    with redirect_stdout(StringIO()):
        model, opts, scalerX, scalerU, ckpt = load_rom(REPO_ROOT, checkpoint=CHECKPOINT or None)

    if N_CONTROL_STEPS * CONTROL_HOLD_FOM != N_FOM_STEPS:
        raise ValueError("The control timing is inconsistent with the FOM time grid.")
    if N_CONTROL_STEPS * CONTROL_HOLD_ROM != N_ROM_STEPS:
        raise ValueError("The control timing is inconsistent with the ROM time grid.")

    x0 = np.array(X0, dtype=np.float32).reshape(1, -1)
    if x0.shape[1] != opts["n_x"]:
        raise ValueError(f"X0 must contain {opts['n_x']} values.")

    control_blocks = build_control_blocks(N_CONTROL_STEPS, opts["n_u"])

    time_fom, x_fom = simulate_fom(
        x0=x0,
        control_blocks=control_blocks,
        dt_control=DT_CONTROL,
        t_final=T_FINAL,
        ts_fom=TS_FOM,
        n_x=opts["n_x"],
    )

    u_traj_rom = expand_control_blocks(control_blocks, N_ROM_STEPS, CONTROL_HOLD_ROM)

    scale_x, scale_u = opts["scale"]
    x0_model = scalerX.transform(x0) if scale_x else x0
    u_model = scalerU.transform(u_traj_rom) if scale_u else u_traj_rom

    x_model, z_traj = rollout_model(model, x0_model, u_model)
    x_rom = scalerX.inverse_transform(x_model) if scale_x else x_model
    time_rom = np.linspace(0.0, T_FINAL, num=N_ROM_STEPS + 1, endpoint=True, dtype=np.float64)
    if x_rom.shape[0] != time_rom.shape[0]:
        raise ValueError("The ROM trajectory does not match the time grid defined by TS_ROM.")

    out_dir = REPO_ROOT / "fig" / "ROM"
    out_dir.mkdir(parents=True, exist_ok=True)
    states_path = out_dir / "states_compare.pdf"
    latent_path = out_dir / "latent_z.png"
    control_path = out_dir / "control.png"

    plot_state_comparison(x_fom, time_fom, x_rom, time_rom, states_path)
    plot_latent_trajectory(z_traj, TS_ROM, latent_path)
    plot_control_trajectory(control_blocks, T_FINAL, control_path)

    architecture = tuple(layer["nodes"] for layer in opts["encoder"]["layers"])
    print_checkpoint_summary("ROM Validation", [(ckpt, opts["n_z"], architecture)], REPO_ROOT)


if __name__ == "__main__":
    main()
