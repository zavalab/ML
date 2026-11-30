"""Compare the FOM optimum with ROM controls replayed on the diffusion FOM."""

from __future__ import annotations

# --- Imports and project paths ---
import csv
import os
from pathlib import Path
import sys
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from script.step_01_generate_data import (
    CONTROL_SNAPSHOT_COLS,
    CONTROL_SNAPSHOT_ROWS,
    DiffusionSystem,
    control_to_patch_field,
)
from src.utils import format_repo_path, print_checkpoint_summary


# --- Saved solutions and output paths ---
FOM_RESULT_PATH = REPO_ROOT / "ocp_solutions" / "fom_ocp_pyomo_result.npz"
FOM_ROM_METRICS_PATH = REPO_ROOT / "ocp_solutions" / "fom_objective_rom_controls.csv"

# Keep the largest latent dimension for the snapshot and terminal surface comparisons.
OCP_RESULTS = (
    "ocp_solutions/ocp_result_ckpt_0803_161301_ep8805.npz",  # n_z = 5
    "ocp_solutions/ocp_result_ckpt_0803_161355_ep3267.npz",  # n_z = 10
    "ocp_solutions/ocp_result_ckpt_0803_161454_ep7889.npz",  # n_z = 20
    "ocp_solutions/ocp_result_ckpt_0802_062551_ep9860.npz",  # n_z = 30
    "ocp_solutions/ocp_result_ckpt_0730_062518_ep9631.npz",  # n_z = 40
)

OUT_DIR = REPO_ROOT / "fig" / "OCP_COMPARE"

# --- Objective weights and physical units ---
# Weights for the reported cost in physical units (Table S6).
W_TERM = 1.0
W_U = 1e-5
W_DU = 3.6e-4
CONTROL_PHYSICAL_SCALE = 10.0
TEMPERATURE_SCALE = 10.0
TEMPERATURE_OFFSET_C = 20.0

# --- Figure settings ---
SURFACE_CMAP = "inferno"
ERROR_CMAP = "coolwarm"
CONTOUR_LEVELS = 14
SURFACE_TEMPERATURE_MIN_C = 20.0
SURFACE_TEMPERATURE_MAX_C = 27.0
SURFACE_TEMPERATURE_GRID_TICKS_C = (20.0, 23.5, 27.0)
SURFACE_TEMPERATURE_MINOR_GRID_C = tuple(
    0.5 * (lower + upper)
    for lower, upper in zip(
        SURFACE_TEMPERATURE_GRID_TICKS_C[:-1],
        SURFACE_TEMPERATURE_GRID_TICKS_C[1:],
    )
)
SURFACE_COLOR_MIN_C = 20.0
SURFACE_COLOR_MAX_C = 26.0

# Make the standard MacTeX installation available to Matplotlib when present.
TEX_BIN = Path("/Library/TeX/texbin")
if TEX_BIN.is_dir() and str(TEX_BIN) not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = f"{TEX_BIN}{os.pathsep}{os.environ.get('PATH', '')}"

TRACKING_PLOT_STYLE = {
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
SURFACE_PLOT_STYLE = {
    **TRACKING_PLOT_STYLE,
    "axes.titlesize": 12,
    "savefig.facecolor": "none",
    "text.color": "black",
    "xtick.color": "0.2",
    "ytick.color": "0.2",
}
TRACKING_COLORS = (
    "#2B2B2B",
    "#B24A3A",
    "#4F7D5B",
    "#7566A8",
    "#B58B2A",
    "#3E8A8A",
    "#8C8C8C",
    "#A05A3C",
    "#5E6F8B",
    "#7A557A",
)
TRACKING_LINESTYLES = ("--", "-.", ":", (0, (5, 2)))


# --- Saved solution data ---
class ROMResult(NamedTuple):
    checkpoint: str
    n_z: int
    architecture: tuple[int, ...]
    controls: np.ndarray
    terminal_patch: np.ndarray


def resolve_ocp_result_paths() -> list[Path]:
    """Validate the configured ROM solution paths in their original order."""
    if not OCP_RESULTS:
        raise ValueError("OCP_RESULTS must contain at least one ROM solution.")

    result_paths = []
    for configured_path in OCP_RESULTS:
        result_path = REPO_ROOT / Path(configured_path).expanduser()
        if not result_path.is_file():
            raise FileNotFoundError(
                f"ROM OCP solution not found: {format_repo_path(result_path, REPO_ROOT)}. "
                "Run script/step_05_run_ocp.py first."
            )
        result_paths.append(result_path)

    if len(set(result_paths)) != len(result_paths):
        raise ValueError("OCP_RESULTS contains duplicate paths.")
    return result_paths


def load_rom_result(path: Path, diffusion: DiffusionSystem) -> ROMResult:
    """Read the optimal controls, terminal state, and checkpoint metadata."""
    with np.load(path, allow_pickle=False) as payload:
        required = {"u_opt_phys", "x_opt_phys", "checkpoint_used", "n_z", "encoder_nodes"}
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"Missing required fields in {path}: {', '.join(missing)}.")
        controls = np.asarray(payload["u_opt_phys"], dtype=np.float64)
        states = np.asarray(payload["x_opt_phys"], dtype=np.float64)
        checkpoint = payload["checkpoint_used"].item()
        if isinstance(checkpoint, bytes):
            checkpoint = checkpoint.decode("utf-8")
        n_z = int(payload["n_z"].item())
        architecture = tuple(int(nodes) for nodes in payload["encoder_nodes"])

    if controls.ndim != 2 or controls.shape[1] != diffusion.nu or len(controls) == 0:
        raise ValueError(
            f"Expected ROM controls with shape (N, {diffusion.nu}) and N > 0 in {path}. "
            f"Got {controls.shape}."
        )

    if states.ndim != 2 or states.shape[1] != diffusion.ns or len(states) == 0:
        raise ValueError(
            f"Expected ROM states with shape (N+1, {diffusion.ns}) in {path}. Got {states.shape}."
        )
    return ROMResult(checkpoint, n_z, architecture, controls, states[-1].reshape(diffusion.patch_shape).copy())


def load_fom_result(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"FOM OCP solution not found: {path}. Run script/step_07_fom_ocp_pyomo.py first.")

    with np.load(path, allow_pickle=False) as payload:
        required = {"u_opt_phys", "x_patch_fom", "x_ref_patch", "time"}
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"Missing required fields in {path}: {', '.join(missing)}.")

        return {
            "u": np.asarray(payload["u_opt_phys"], dtype=np.float64),
            "x_patch_fom": np.asarray(payload["x_patch_fom"], dtype=np.float64),
            "x_ref_patch": np.asarray(payload["x_ref_patch"], dtype=np.float64),
            "time": np.asarray(payload["time"], dtype=np.float64).reshape(-1),
        }


# --- FOM replay and objective metrics ---
def simulate_fom_with_control(
    diffusion: DiffusionSystem,
    x0_patch: np.ndarray,
    u_traj: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_steps = len(u_traj)
    diffusion.tsim = n_steps * dt
    controls = {
        "t": np.linspace(0.0, diffusion.tsim, num=n_steps, endpoint=False),
        "u": u_traj,
    }
    time_grid, x_patch, _ = diffusion.simulateModel(x0_patch, controls, ts=dt)
    return time_grid, x_patch


def evaluate_fom_objective(
    x_patch_fom: np.ndarray,
    u_rom: np.ndarray,
    reference_patch: np.ndarray,
    dt: float,
) -> tuple[float, float]:
    """Evaluate the reported objective and terminal RMSE in physical units."""
    states = np.asarray(x_patch_fom, dtype=np.float64)
    controls = np.asarray(u_rom, dtype=np.float64)
    reference = np.asarray(reference_patch, dtype=np.float64).reshape(-1)

    if controls.ndim != 2:
        raise ValueError(f"Expected a two-dimensional control trajectory. Got {controls.shape}.")
    if states.ndim != 2 or states.shape[1] != reference.size:
        raise ValueError(
            f"Expected FOM states with shape (N+1, {reference.size}). Got {states.shape}."
        )

    n_steps = controls.shape[0]
    if states.shape[0] != n_steps + 1:
        raise ValueError(
            "The FOM trajectory must have one more state than control interval. "
            f"Got {states.shape[0]} states and {n_steps} control intervals."
        )
    if n_steps < 1:
        raise ValueError("At least one control interval is required to evaluate the objective.")

    t_final = n_steps * float(dt)
    w_track = float(dt) / t_final
    state_errors_c = TEMPERATURE_SCALE * (states[1:] - reference.reshape(1, -1))
    heat_flux = CONTROL_PHYSICAL_SCALE * controls
    heat_flux_changes = np.diff(heat_flux, axis=0)

    tracking_cost = w_track * np.sum(np.mean(state_errors_c**2, axis=1))
    terminal_mse_c = np.mean(state_errors_c[-1] ** 2)
    terminal_cost = W_TERM * terminal_mse_c
    control_cost = W_U * np.sum(np.mean(heat_flux**2, axis=1))
    delta_control_cost = W_DU * np.sum(np.mean(heat_flux_changes**2, axis=1))

    objective = tracking_cost + terminal_cost + control_cost + delta_control_cost
    terminal_rmse_c = np.sqrt(terminal_mse_c)
    return float(objective), float(terminal_rmse_c)


def save_fom_rom_metrics(rows: list[tuple[int | str, float, float]]) -> None:
    """Save the FOM objective and terminal RMSE for each control sequence."""
    FOM_ROM_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ("n_z", "objective_fom", "terminal_state_rmse_c")
    with FOM_ROM_METRICS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fieldnames)
        writer.writerows(rows)


# --- Control snapshot comparison ---
def plot_control_snapshot_comparison(
    diffusion: DiffusionSystem,
    u_fom: np.ndarray,
    u_rom: np.ndarray,
    time_grid: np.ndarray,
    out_path: Path,
) -> None:
    n_compare = min(u_fom.shape[0], u_rom.shape[0], time_grid.shape[0])
    if n_compare < 1:
        raise ValueError("At least one shared control interval is required.")
    n_snapshots = CONTROL_SNAPSHOT_ROWS // 2 * CONTROL_SNAPSHOT_COLS
    indices = np.linspace(0, n_compare - 1, num=n_snapshots, dtype=int)

    fig, axs = plt.subplots(CONTROL_SNAPSHOT_ROWS, CONTROL_SNAPSHOT_COLS, figsize=(18, 14))
    control_vmin = float(min(np.min(u_fom[:n_compare]), np.min(u_rom[:n_compare])))
    control_vmax = float(max(np.max(u_fom[:n_compare]), np.max(u_rom[:n_compare])))
    control_cmap = plt.get_cmap("coolwarm").copy()
    control_cmap.set_bad(color="white")
    # Pair FOM and ROM controls in adjacent rows using one color scale.
    for position, idx in enumerate(indices):
        block, col = divmod(position, CONTROL_SNAPSHOT_COLS)
        for row_offset, label, controls in ((0, "FOM", u_fom), (1, "ROM", u_rom)):
            ax = axs[2 * block + row_offset, col]
            ax.set_facecolor("white")
            image_handle = ax.imshow(
                control_to_patch_field(diffusion, controls[idx]),
                cmap=control_cmap, origin="lower", vmin=control_vmin, vmax=control_vmax,
            )
            ax.set(title=f"{label} t={time_grid[idx]:.0f}", xticks=[], yticks=[])

    fig.suptitle("Control snapshots for FOM and ROM")
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.97))
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(image_handle, cax=cbar_ax)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --- Tracking and control RMSE figure ---
def plot_tracking_rmse_comparison(
    x_patch_fom: np.ndarray,
    time_fom: np.ndarray,
    rom_tracking_curves: list[tuple[int, np.ndarray, np.ndarray]],
    reference_patch: np.ndarray,
    u_fom: np.ndarray,
    rom_controls: list[tuple[int, np.ndarray]],
    control_time_grid: np.ndarray,
    out_path: Path,
) -> None:
    reference_flat = np.asarray(reference_patch, dtype=np.float64).reshape(-1)
    rmse_fom = TEMPERATURE_SCALE * np.sqrt(
        np.mean((x_patch_fom - reference_flat.reshape(1, -1)) ** 2, axis=1)
    )
    control_rmse_curves: list[tuple[int, np.ndarray, np.ndarray]] = []
    sorted_n_z = [n_z for n_z, _, _ in rom_tracking_curves]
    width_step = 0.8 / max(len(sorted_n_z) - 1, 1)
    line_width_by_n_z = {
        n_z: 1.8 - index * width_step
        for index, n_z in enumerate(sorted_n_z)
    }
    for n_z, u_rom in rom_controls:
        n_compare = min(
            u_fom.shape[0],
            u_rom.shape[0],
            control_time_grid.shape[0],
        )
        control_difference = u_fom[:n_compare] - u_rom[:n_compare]
        control_rmse = CONTROL_PHYSICAL_SCALE * np.sqrt(
            np.mean(control_difference**2, axis=1)
        )
        control_rmse_curves.append(
            (n_z, control_time_grid[:n_compare], control_rmse)
        )

    with mpl.rc_context(TRACKING_PLOT_STYLE):
        fig, (ax_tracking, ax_control) = plt.subplots(
            2,
            1,
            figsize=(7.5, 6.2),
            sharex=True,
            gridspec_kw={"height_ratios": [1.7, 1.0]},
        )
        ax_tracking.plot(
            time_fom,
            rmse_fom,
            color="#3B6EA5",
            linewidth=1.8,
            linestyle="-",
            label=r"$\mathrm{FOM}$",
        )
        state_rmse_curves = [rmse_fom]
        for series_index, (n_z, time_rom, x_patch_rom_on_fom) in enumerate(
            rom_tracking_curves
        ):
            rmse_rom = TEMPERATURE_SCALE * np.sqrt(
                np.mean(
                    (x_patch_rom_on_fom - reference_flat.reshape(1, -1)) ** 2,
                    axis=1,
                )
            )
            ax_tracking.plot(
                time_rom,
                rmse_rom,
                color=TRACKING_COLORS[series_index % len(TRACKING_COLORS)],
                linewidth=line_width_by_n_z[n_z],
                linestyle=TRACKING_LINESTYLES[
                    series_index % len(TRACKING_LINESTYLES)
                ],
                label=rf"$n_z={n_z}$",
            )
            state_rmse_curves.append(rmse_rom)

        for series_index, (n_z, control_time, control_rmse) in enumerate(
            control_rmse_curves
        ):
            ax_control.plot(
                control_time,
                control_rmse,
                color=TRACKING_COLORS[series_index % len(TRACKING_COLORS)],
                linewidth=line_width_by_n_z[n_z],
                linestyle=TRACKING_LINESTYLES[
                    series_index % len(TRACKING_LINESTYLES)
                ],
            )

        time_candidates = [float(np.max(time_fom))]
        time_candidates.extend(
            float(np.max(time_rom)) for _, time_rom, _ in rom_tracking_curves
        )
        time_candidates.extend(
            float(np.max(control_time))
            for _, control_time, _ in control_rmse_curves
        )
        time_major_tick = 2.0
        time_max = time_major_tick * np.ceil(max(time_candidates) / time_major_tick)

        state_major_tick = 0.5
        state_max = max(float(np.max(curve)) for curve in state_rmse_curves)
        state_upper = state_major_tick * np.ceil(state_max / state_major_tick)

        control_major_tick = 1.0
        control_max = max(
            float(np.max(control_rmse))
            for _, _, control_rmse in control_rmse_curves
        )
        control_upper = control_major_tick * np.ceil(
            control_max / control_major_tick
        )

        ax_tracking.set_ylim(0.0, state_upper)
        ax_tracking.set_ylabel(
            r"$\mathrm{RMSE}_{x}\;[^\circ\mathrm{C}]$",
            labelpad=8,
        )
        ax_tracking.yaxis.set_major_locator(MultipleLocator(state_major_tick))
        ax_tracking.yaxis.set_minor_locator(MultipleLocator(state_major_tick / 2.0))
        ax_tracking.legend(
            loc="upper right",
            frameon=False,
            ncol=1,
            handlelength=2.2,
            columnspacing=1.0,
        )

        ax_control.set_ylim(0.0, control_upper)
        ax_control.set_xlabel(r"$t\;[\mathrm{s}]$", labelpad=8)
        ax_control.set_ylabel(
            r"$\mathrm{RMSE}_{u}\;[\mathrm{W\,m^{-2}}]$",
            labelpad=8,
        )
        ax_control.yaxis.set_major_locator(MultipleLocator(control_major_tick))
        ax_control.yaxis.set_minor_locator(MultipleLocator(control_major_tick / 2.0))

        for ax in (ax_tracking, ax_control):
            ax.set_xlim(0.0, time_max)
            ax.xaxis.set_major_locator(MultipleLocator(time_major_tick))
            ax.xaxis.set_minor_locator(MultipleLocator(time_major_tick / 2.0))
            ax.grid(True, which="major", color="0.86", linewidth=0.8, alpha=0.65)
            ax.grid(True, which="minor", color="0.93", linewidth=0.5, alpha=0.55)
            ax.tick_params(
                axis="both",
                which="major",
                length=5,
                width=0.8,
                color="0.25",
            )
            ax.tick_params(
                axis="both",
                which="minor",
                length=3,
                width=0.6,
                color="0.35",
            )
            for spine in ax.spines.values():
                spine.set_color("0.2")
                spine.set_linewidth(0.8)

        fig.tight_layout(pad=1.0)
        fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)


# --- Terminal state and error surfaces ---
def build_surface_grid(patch_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = patch_shape
    x = np.arange(cols, dtype=np.float64)
    y = np.arange(rows, dtype=np.float64)
    return np.meshgrid(x, y)


def draw_3d_box_edges(
    ax,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    z_limits: tuple[float, float],
) -> None:
    """Draw the 12 edges of the 3D plot box."""
    x_min, x_max = x_limits
    y_min, y_max = y_limits
    z_min, z_max = z_limits
    edges = (
        ((x_min, x_max), (y_min, y_min), (z_min, z_min)),
        ((x_min, x_max), (y_max, y_max), (z_min, z_min)),
        ((x_min, x_min), (y_min, y_max), (z_min, z_min)),
        ((x_max, x_max), (y_min, y_max), (z_min, z_min)),
        ((x_min, x_max), (y_max, y_max), (z_max, z_max)),
        ((x_min, x_min), (y_min, y_max), (z_max, z_max)),
        ((x_min, x_min), (y_min, y_min), (z_min, z_max)),
        ((x_min, x_min), (y_max, y_max), (z_min, z_max)),
        ((x_max, x_max), (y_min, y_min), (z_min, z_max)),
        ((x_max, x_max), (y_max, y_max), (z_min, z_max)),
    )
    for x_values, y_values, z_values in edges:
        ax.plot(
            x_values,
            y_values,
            z_values,
            color="0.22",
            linewidth=0.64,
            alpha=0.8,
            solid_capstyle="butt",
        )


def draw_3d_wall_grid(
    ax,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    z_limits: tuple[float, float],
    major_z: tuple[float, ...],
    minor_z: tuple[float, ...],
) -> None:
    """Draw major and minor grid lines on the back walls."""
    x_min, x_max = x_limits
    y_min, y_max = y_limits
    z_min, z_max = z_limits
    x_span = x_max - x_min
    y_span = y_max - y_min

    major_style = {
        "color": (0.86, 0.86, 0.86, 0.65),
        "linewidth": 0.8,
    }
    minor_style = {
        "color": (0.93, 0.93, 0.93, 0.55),
        "linewidth": 0.5,
    }

    for ticks, style in ((major_z, major_style), (minor_z, minor_style)):
        for z_value in ticks:
            ax.plot((x_min, x_max), (y_max, y_max), (z_value, z_value), **style)
            ax.plot((x_min, x_min), (y_min, y_max), (z_value, z_value), **style)

    for fraction, style in (
        (0.25, minor_style),
        (0.50, major_style),
        (0.75, minor_style),
    ):
        x_value = x_min + fraction * x_span
        y_value = y_min + fraction * y_span
        ax.plot((x_value, x_value), (y_max, y_max), (z_min, z_max), **style)
        ax.plot((x_min, x_min), (y_value, y_value), (z_min, z_max), **style)


def plot_surface(
    ax,
    xx: np.ndarray,
    yy: np.ndarray,
    zz: np.ndarray,
    *,
    title: str,
    zmin: float,
    zmax: float,
    color_vmin: float,
    color_vmax: float,
    cmap: str,
    z_grid_ticks: tuple[float, ...],
    z_label_ticks: tuple[float, ...],
    strip_z_tick_zeros: bool,
    left_align_z_ticks: bool,
    z_tick_pad: float,
    major_grid_z: tuple[float, ...],
    minor_grid_z: tuple[float, ...],
) -> None:
    x_limits = (float(xx.min()), float(xx.max()))
    y_limits = (float(yy.min()), float(yy.max()))
    z_limits = (float(zmin), float(zmax))
    contour_levels = np.linspace(
        color_vmin,
        color_vmax,
        CONTOUR_LEVELS + 1,
    )
    ax.plot_surface(
        xx,
        yy,
        zz,
        cmap=cmap,
        vmin=color_vmin,
        vmax=color_vmax,
        alpha=0.85,
        linewidth=0.18,
        edgecolor="black",
        antialiased=True,
        rcount=zz.shape[0],
        ccount=zz.shape[1],
    )
    floor_contours = ax.contourf(
        xx,
        yy,
        np.clip(zz, color_vmin, color_vmax),
        zdir="z",
        offset=z_limits[0],
        levels=contour_levels,
        cmap=cmap,
        vmin=color_vmin,
        vmax=color_vmax,
        antialiased=True,
    )
    floor_contours.set_edgecolor("0.12")
    floor_contours.set_linewidth(0.55)
    ax.set_title(title, pad=2)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlim(*z_limits)
    ax.view_init(elev=26, azim=-58)
    ax.set_proj_type("persp", focal_length=0.95)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.set_xticks(np.linspace(*x_limits, num=3))
    ax.set_yticks(np.linspace(*y_limits, num=3))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticks(z_grid_ticks)
    tick_labels = []
    for value in z_grid_ticks:
        formatted = f"{value:.1f}"
        if strip_z_tick_zeros:
            formatted = formatted.rstrip("0").rstrip(".")
        tick_labels.append(rf"${formatted}\,^\circ\mathrm{{C}}$" if value in z_label_ticks else "")
    z_tick_labels = ax.set_zticklabels(tick_labels)
    for label in z_tick_labels:
        if left_align_z_ticks:
            label.set_horizontalalignment("left")
        label.set_clip_on(False)
    ax.tick_params(
        axis="z",
        which="major",
        length=4,
        width=0.8,
        pad=z_tick_pad,
        labelsize=11,
        colors="0.2",
    )
    ax.grid(False)
    ax.set_facecolor("none")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor("0.15")
        axis.pane.set_linewidth(0.8)
        axis.line.set_color("0.15")
        axis.line.set_linewidth(0.8)
    ax.set_box_aspect((1.0, 1.0, 0.78))
    draw_3d_wall_grid(ax, x_limits, y_limits, z_limits, major_grid_z, minor_grid_z)
    draw_3d_box_edges(ax, x_limits, y_limits, z_limits)


def plot_terminal_surfaces_3d(
    reference_patch: np.ndarray,
    rom_patch: np.ndarray,
    fom_fom_patch: np.ndarray,
    fom_rom_patch: np.ndarray,
    out_path: Path,
) -> None:
    temperature_reference = TEMPERATURE_SCALE * reference_patch + TEMPERATURE_OFFSET_C
    temperature_fom_fom = TEMPERATURE_SCALE * fom_fom_patch + TEMPERATURE_OFFSET_C
    temperature_rom_rom = TEMPERATURE_SCALE * rom_patch + TEMPERATURE_OFFSET_C
    temperature_fom_rom = TEMPERATURE_SCALE * fom_rom_patch + TEMPERATURE_OFFSET_C
    error_fom_fom = TEMPERATURE_SCALE * (reference_patch - fom_fom_patch)
    error_fom_rom = TEMPERATURE_SCALE * (reference_patch - fom_rom_patch)

    error_abs_max = max(
        float(np.max(np.abs(error_fom_fom))),
        float(np.max(np.abs(error_fom_rom))),
    )
    error_limit = max(0.1, float(np.ceil(10.0 * error_abs_max) / 10.0))
    error_grid_ticks = tuple(np.linspace(-error_limit, error_limit, 5))
    error_label_ticks = (-error_limit, 0.0, error_limit)
    error_major_grid = (0.0,)
    error_minor_grid = (-0.5 * error_limit, 0.5 * error_limit)

    xx, yy = build_surface_grid(reference_patch.shape)
    temperature_vmin = SURFACE_TEMPERATURE_MIN_C
    temperature_vmax = SURFACE_TEMPERATURE_MAX_C

    panel_data = (
        (
            temperature_reference,
            r"$\bm{x}_{\mathrm{ref}}$",
            False,
        ),
        (
            temperature_rom_rom,
            r"$\bm{x}_{\mathrm{ROM}}\!\left(\bm{u}^{\star}_{\mathrm{ROM}}\right)$",
            False,
        ),
        (
            temperature_fom_fom,
            r"$\bm{x}_{\mathrm{FOM}}\!\left(\bm{u}^{\star}_{\mathrm{FOM}}\right)$",
            False,
        ),
        (
            temperature_fom_rom,
            r"$\bm{x}_{\mathrm{FOM}}\!\left(\bm{u}^{\star}_{\mathrm{ROM}}\right)$",
            False,
        ),
        (
            error_fom_fom,
            r"$\bm{e}_{\mathrm{FOM}}\!\left(\bm{u}^{\star}_{\mathrm{FOM}}\right)$",
            True,
        ),
        (
            error_fom_rom,
            r"$\bm{e}_{\mathrm{FOM}}\!\left(\bm{u}^{\star}_{\mathrm{ROM}}\right)$",
            True,
        ),
    )

    nrows, ncols = 3, 2
    with mpl.rc_context(SURFACE_PLOT_STYLE):
        fig = plt.figure(figsize=(5.2, 7.5))
        grid = fig.add_gridspec(nrows, ncols, wspace=0.32, hspace=0.08)
        axes = [
            fig.add_subplot(grid[row, col], projection="3d")
            for row in range(nrows)
            for col in range(ncols)
        ]
        for ax, (panel_values, title, is_error) in zip(
            axes,
            panel_data,
            strict=True,
        ):
            if is_error:
                plot_surface(
                    ax,
                    xx,
                    yy,
                    panel_values,
                    title=title,
                    zmin=-error_limit,
                    zmax=error_limit,
                    color_vmin=-error_limit,
                    color_vmax=error_limit,
                    cmap=ERROR_CMAP,
                    z_grid_ticks=error_grid_ticks,
                    z_label_ticks=error_label_ticks,
                    strip_z_tick_zeros=False,
                    left_align_z_ticks=False,
                    z_tick_pad=4.55,
                    major_grid_z=error_major_grid,
                    minor_grid_z=error_minor_grid,
                )
            else:
                plot_surface(
                    ax,
                    xx,
                    yy,
                    panel_values,
                    title=title,
                    zmin=temperature_vmin,
                    zmax=temperature_vmax,
                    color_vmin=SURFACE_COLOR_MIN_C,
                    color_vmax=SURFACE_COLOR_MAX_C,
                    cmap=SURFACE_CMAP,
                    z_grid_ticks=SURFACE_TEMPERATURE_GRID_TICKS_C,
                    z_label_ticks=SURFACE_TEMPERATURE_GRID_TICKS_C,
                    strip_z_tick_zeros=True,
                    left_align_z_ticks=True,
                    z_tick_pad=-4.0,
                    major_grid_z=SURFACE_TEMPERATURE_GRID_TICKS_C,
                    minor_grid_z=SURFACE_TEMPERATURE_MINOR_GRID_C,
                )

        fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.98)
        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            transparent=True,
        )
        plt.close(fig)


# --- Script entry point ---
def main() -> None:
    diffusion = DiffusionSystem()
    rom_results = [load_rom_result(path, diffusion) for path in resolve_ocp_result_paths()]
    rom_results.sort(key=lambda result: result.n_z, reverse=True)
    selected_rom = rom_results[0]

    fom_result = load_fom_result(FOM_RESULT_PATH)
    u_fom = fom_result["u"]
    if u_fom.ndim != 2 or u_fom.shape[1] != diffusion.nu or len(u_fom) == 0:
        raise ValueError(
            f"Expected FOM controls with shape (N, {diffusion.nu}) and N > 0. Got {u_fom.shape}."
        )

    time_grid = fom_result["time"]
    n_fom_states = len(u_fom) + 1
    if len(time_grid) < n_fom_states:
        raise ValueError("The FOM time grid must contain N+1 samples for N control intervals.")
    dt = float(time_grid[1] - time_grid[0])
    control_time_grid = time_grid[:len(u_fom)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_control_snapshot_comparison(
        diffusion, u_fom, selected_rom.controls, control_time_grid,
        OUT_DIR / "control_snapshots_compare.png",
    )

    # Replay each control sequence on the FOM over its common horizon with the FOM optimum.
    reference_patch = fom_result["x_ref_patch"]
    fom_states = fom_result["x_patch_fom"]
    x0_patch = fom_states[0].reshape(diffusion.patch_shape)
    objective, terminal_rmse = evaluate_fom_objective(
        fom_states[:n_fom_states], u_fom, reference_patch, dt,
    )
    metric_rows: list[tuple[int | str, float, float]] = [("FOM", objective, terminal_rmse)]
    rom_controls = []
    rom_tracking_curves = []
    for result in rom_results:
        controls = result.controls[:len(u_fom)]
        time, states = simulate_fom_with_control(diffusion, x0_patch, controls, dt)
        rom_controls.append((result.n_z, controls))
        rom_tracking_curves.append((result.n_z, time, states))
        objective, terminal_rmse = evaluate_fom_objective(states, controls, reference_patch, dt)
        metric_rows.append((result.n_z, objective, terminal_rmse))
    save_fom_rom_metrics(metric_rows)

    plot_tracking_rmse_comparison(
        fom_states[:n_fom_states],
        time_grid[:n_fom_states],
        rom_tracking_curves,
        reference_patch,
        u_fom,
        rom_controls,
        control_time_grid,
        OUT_DIR / "tracking_rmse_compare.pdf",
    )

    # The first replay in descending n_z order matches the selected ROM.
    fom_terminal_patch = fom_states[-1].reshape(diffusion.patch_shape)
    fom_rom_terminal_patch = rom_tracking_curves[0][2][-1].reshape(diffusion.patch_shape)
    plot_terminal_surfaces_3d(
        reference_patch, selected_rom.terminal_patch, fom_terminal_patch, fom_rom_terminal_patch,
        OUT_DIR / "terminal_surfaces_3d_compare_transposed.pdf",
    )

    print_checkpoint_summary(
        "OCP Control Comparison",
        ((result.checkpoint, result.n_z, result.architecture) for result in rom_results),
        REPO_ROOT,
    )


if __name__ == "__main__":
    main()
