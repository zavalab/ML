"""Compare KSE full-order trajectories driven by FOM- and ROM-based controls."""

from __future__ import annotations

# --- Imports and project paths ---
import csv
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import QuadMesh
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

from script.step_01_generate_data import KSESystem
from src.utils import print_checkpoint_summary, saved_checkpoint_row


# --- Solution files and output paths ---
# Both sets store full-order trajectories. The FOM result uses controls optimized
# with the full model. The MPC results use controls optimized with each ROM.
FOM_FOM_RESULT = "ocp_solutions/fom_ocp_pyomo_result.npz"
FOM_ROM_RESULTS = (
    "ocp_solutions/ocp_kse_zero_ref_mpc_nz20.npz",
    "ocp_solutions/ocp_kse_zero_ref_mpc_nz30.npz",
    "ocp_solutions/ocp_kse_zero_ref_mpc_nz40.npz",
)
TERMINAL_RMSE_OUT_PATH = REPO_ROOT / "ocp_solutions" / "fom_terminal_rmse_rom_controls.csv"
CONTROL_OUT_PATH = "fig/OCP_compare/control_rmse_fom_fom_rom.png"
COMBINED_OUT_PATH = "fig/OCP_compare/tracking_rmse_final_state_profile.pdf"
CONTROL_COMPARE_OUT_PATH = "fig/OCP_compare/control_compare_fom_rom_nz40.pdf"
STATE_COMPARE_OUT_PATH = "fig/OCP_compare/states_compare_fom_fom_rom_nz40.pdf"
STATE_CONTROL_OUT_PATH = "fig/OCP_compare/fom_rom_state_and_control_nz40.pdf"

# --- Plot style ---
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
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
}
ROM_COLORS = ("#2B2B2B", "#B24A3A", "#4F7D5B")
ROM_LINESTYLES = ("--", "-.", ":")
ERROR_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "muted_error",
    ("#496A73", "#F2F2F0", "#7A4D55"),
    N=256,
)


# --- Load and validate solutions ---
def resolve_path(configured_path: str) -> Path:
    path = REPO_ROOT / Path(configured_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Required OCP result file not found: {path}")
    return path


def load_fom_fom(path: Path) -> dict[str, object]:
    """Load the full-order replay of controls optimized with Pyomo."""
    required = {"time", "x_fom_simulated", "x_ref", "x0", "u_opt_phys", "dt"}
    with np.load(path, allow_pickle=False) as payload:
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"Missing required fields in {path}: {missing}")
        time = np.asarray(payload["time"], dtype=np.float64).reshape(-1)
        return {
            "time": time,
            "state": np.asarray(payload["x_fom_simulated"], dtype=np.float64),
            "reference": np.asarray(payload["x_ref"], dtype=np.float64).reshape(-1),
            "x0": np.asarray(payload["x0"], dtype=np.float64).reshape(-1),
            "control_time": time[:-1],
            "control": np.asarray(payload["u_opt_phys"], dtype=np.float64),
            "dt": float(np.asarray(payload["dt"]).item()),
        }


def load_fom_rom(path: Path) -> dict[str, object]:
    """Load the full-order replay and checkpoint metadata for a ROM MPC run."""
    required = {
        "time_fom",
        "x_fom_phys",
        "x_ref",
        "x0_original",
        "time_control",
        "u_opt_phys",
        "dt",
    }
    with np.load(path, allow_pickle=False) as payload:
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"Missing required fields in {path}: {missing}")
        n_z = payload["z_opt"].shape[1] if "z_opt" in payload else None
        checkpoint_row = saved_checkpoint_row(payload, REPO_ROOT, n_z)
        if checkpoint_row[1] is None:
            raise ValueError(f"Could not determine the latent dimension for {path}.")
        return {
            "time": np.asarray(payload["time_fom"], dtype=np.float64).reshape(-1),
            "state": np.asarray(payload["x_fom_phys"], dtype=np.float64),
            "reference": np.asarray(payload["x_ref"], dtype=np.float64).reshape(-1),
            "x0": np.asarray(payload["x0_original"], dtype=np.float64).reshape(-1),
            "control_time": np.asarray(payload["time_control"], dtype=np.float64).reshape(-1),
            "control": np.asarray(payload["u_opt_phys"], dtype=np.float64),
            "dt": float(np.asarray(payload["dt"]).item()),
            "n_z": checkpoint_row[1],
            "checkpoint_row": checkpoint_row,
        }


def validate_results(fom_fom: dict[str, object], fom_rom: dict[str, object]) -> None:
    """Check trajectory shapes and confirm that both experiments share their inputs."""
    for name, result in (("FOM(FOM)", fom_fom), ("FOM(ROM)", fom_rom)):
        time = np.asarray(result["time"])
        state = np.asarray(result["state"])
        reference = np.asarray(result["reference"])
        if state.ndim != 2 or state.shape != (time.size, reference.size):
            raise ValueError(
                f"Expected {name} states with shape ({time.size}, {reference.size}). "
                f"Got {state.shape}."
            )
        if not np.all(np.isfinite(state)):
            raise ValueError(f"The {name} state trajectory contains non-finite values.")

        control_time = np.asarray(result["control_time"])
        control = np.asarray(result["control"])
        if control.ndim != 2 or control.shape[0] != control_time.size:
            raise ValueError(
                f"Expected {name} controls with {control_time.size} time samples. "
                f"Got shape {control.shape}."
            )
        if not np.all(np.isfinite(control)):
            raise ValueError(f"The {name} control trajectory contains non-finite values.")

    comparisons = (
        ("state time grid", fom_fom["time"], fom_rom["time"]),
        ("control time grid", fom_fom["control_time"], fom_rom["control_time"]),
        ("initial state", fom_fom["x0"], fom_rom["x0"]),
        ("reference state", fom_fom["reference"], fom_rom["reference"]),
    )
    for label, first, second in comparisons:
        if np.shape(first) != np.shape(second) or not np.allclose(first, second, rtol=1e-9, atol=1e-10):
            raise ValueError(f"The result files disagree on the {label}.")

    if np.asarray(fom_fom["control"]).shape != np.asarray(fom_rom["control"]).shape:
        raise ValueError("The result files have different control dimensions.")


# --- Comparison metrics ---
def tracking_rmse(state: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(state - reference.reshape(1, -1)), axis=1))


def control_rmse(control_fom: np.ndarray, control_rom: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(control_fom - control_rom), axis=1))


# --- Shared plot formatting ---
def style_curve_axes(ax: Axes, x_major: float, x_minor: float, y_major: float) -> None:
    ax.xaxis.set_major_locator(MultipleLocator(x_major))
    ax.xaxis.set_minor_locator(MultipleLocator(x_minor))
    ax.yaxis.set_major_locator(MultipleLocator(y_major))
    ax.yaxis.set_minor_locator(MultipleLocator(y_major / 2.0))
    ax.grid(True, which="major", color="0.86", linewidth=0.8, alpha=0.65)
    ax.grid(True, which="minor", color="0.93", linewidth=0.5, alpha=0.55)
    ax.tick_params(axis="both", which="major", length=5, width=0.8, color="0.25")
    ax.tick_params(axis="both", which="minor", length=3, width=0.6, color="0.35")
    for spine in ax.spines.values():
        spine.set_color("0.2")
        spine.set_linewidth(0.8)


def plot_rom_curves(
    ax: Axes,
    grid: np.ndarray,
    curves: list[tuple[int, np.ndarray]],
) -> None:
    linewidths = np.linspace(1.7, 1.5, num=len(curves))
    for index, (n_z, values) in enumerate(curves):
        ax.plot(
            grid,
            values,
            color=ROM_COLORS[index % len(ROM_COLORS)],
            linewidth=linewidths[index],
            linestyle=ROM_LINESTYLES[index % len(ROM_LINESTYLES)],
            label=rf"$n_z={n_z}$",
        )


def add_horizontal_colorbar(
    fig: Figure,
    image: ScalarMappable,
    bounds: tuple[float, float, float, float],
    limit: float,
) -> None:
    ticks = (-limit, 0.0, limit)
    colorbar = fig.colorbar(
        image, cax=fig.add_axes(bounds), orientation="horizontal", ticks=ticks,
    )
    # Keep continuous colorbars as vector graphics in the PDF.
    if colorbar.solids is not None:
        colorbar.solids.set_rasterized(False)
    colorbar.set_ticklabels([rf"${value:.1f}$" for value in ticks])
    colorbar.ax.tick_params(which="major", length=4, width=0.8, color="0.25", labelsize=11)
    colorbar.outline.set_edgecolor("0.2")
    colorbar.outline.set_linewidth(0.8)


# --- RMSE curves and final state profiles ---
def plot_control_rmse(
    time: np.ndarray,
    fom_rom_curves: list[tuple[int, np.ndarray]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x_major = 5.0
    x_upper = x_major * np.ceil(float(time[-1]) / x_major)
    y_major = 0.2
    y_max = max(float(np.max(rmse)) for _, rmse in fom_rom_curves)
    y_upper = y_major * np.ceil(y_max / y_major)

    with mpl.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        plot_rom_curves(ax, time, fom_rom_curves)

        ax.set_xlim(0.0, x_upper)
        ax.set_ylim(0.0, y_upper)
        ax.set_xlabel(r"$t$", labelpad=8)
        ax.set_ylabel(r"$\mathrm{RMSE}_{\bm{u}}$", labelpad=8)
        style_curve_axes(ax, x_major, 1.0, y_major)
        ax.legend(loc="upper right", frameon=False, handlelength=2.5)

        fig.tight_layout(pad=1.0)
        fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)


def plot_rmse_and_final_profile(
    time: np.ndarray,
    rmse_fom_fom: np.ndarray,
    fom_rom_curves: list[tuple[int, np.ndarray]],
    space_grid: np.ndarray,
    initial_state: np.ndarray,
    final_fom_fom: np.ndarray,
    final_fom_rom: list[tuple[int, np.ndarray]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    time_major = 5.0
    time_upper = time_major * np.ceil(float(time[-1]) / time_major)
    rmse_major = 0.2
    rmse_max = max(
        float(np.max(rmse_fom_fom)),
        *(float(np.max(rmse)) for _, rmse in fom_rom_curves),
    )
    rmse_upper = rmse_major * np.ceil(rmse_max / rmse_major)

    profiles = [initial_state, final_fom_fom]
    profiles.extend(profile for _, profile in final_fom_rom)
    profile_major = 0.5
    profile_limit = profile_major * np.ceil(
        max(float(np.max(np.abs(profile))) for profile in profiles) / profile_major
    )

    with mpl.rc_context(PLOT_STYLE):
        fig, (ax_rmse, ax_profile) = plt.subplots(2, 1, figsize=(7.5, 7.0))

        ax_rmse.plot(
            time,
            rmse_fom_fom,
            color="#3B6EA5",
            linewidth=1.8,
            linestyle="-",
            label=r"$\mathrm{FOM}$",
        )
        plot_rom_curves(ax_rmse, time, fom_rom_curves)
        ax_rmse.set_xlim(0.0, time_upper)
        ax_rmse.set_ylim(0.0, rmse_upper)
        ax_rmse.set_xlabel(r"$t$", labelpad=8)
        ax_rmse.set_ylabel(r"$\mathrm{RMSE}_{\bm{x}}$", labelpad=8)
        style_curve_axes(ax_rmse, time_major, 1.0, rmse_major)
        ax_rmse.legend(loc="upper right", frameon=False, handlelength=2.5)

        ax_profile.plot(
            space_grid,
            initial_state,
            color="0.55",
            linewidth=1.4,
            linestyle=(0, (5, 1, 1, 1, 1, 1)),
            label=r"$\bm{x}_0$",
        )
        ax_profile.plot(
            space_grid,
            final_fom_fom,
            color="#3B6EA5",
            linewidth=1.8,
            linestyle="-",
            label=r"$\mathrm{FOM}$",
        )
        plot_rom_curves(ax_profile, space_grid, final_fom_rom)
        ax_profile.set_xlim(0.0, 20.0)
        ax_profile.set_ylim(-profile_limit, profile_limit)
        ax_profile.set_xlabel(r"$y$", labelpad=8)
        ax_profile.set_ylabel(
            r"$\bm{x}_{\mathrm{FOM}}\bigl(\bm{u}^{\star}\bigr)$",
            labelpad=8,
        )
        style_curve_axes(ax_profile, 2.5, 1.25, profile_major)
        profile_handles, profile_labels = ax_profile.get_legend_handles_labels()
        ax_profile.legend(
            profile_handles[:1],
            profile_labels[:1],
            loc="lower right",
            frameon=False,
            handlelength=2.5,
        )

        fig.tight_layout(pad=0.9, h_pad=1.5)
        fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)


# --- Detailed state and control figures ---
def plot_control_field(
    ax: Axes,
    time_edges: np.ndarray,
    control: np.ndarray,
    cmap: str | Colormap,
    limit: float,
) -> QuadMesh:
    """Draw one vector cell per actuator and control interval."""
    actuator_edges = np.arange(control.shape[1] + 1) + 0.5
    return ax.pcolormesh(
        time_edges, actuator_edges, control.T,
        shading="flat", cmap=cmap, vmin=-limit, vmax=limit,
    )


def plot_control_comparison(
    control_time: np.ndarray,
    dt: float,
    control_fom: np.ndarray,
    control_rom: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    control_time = np.asarray(control_time, dtype=np.float64).reshape(-1)
    control_fom = np.asarray(control_fom, dtype=np.float64)
    control_rom = np.asarray(control_rom, dtype=np.float64)
    if control_fom.shape != control_rom.shape:
        raise ValueError(
            "The FOM and ROM controls must have the same shape. "
            f"Got {control_fom.shape} and {control_rom.shape}."
        )
    if control_fom.ndim != 2 or control_fom.shape[0] != control_time.size:
        raise ValueError("The control time grid does not match the control trajectories.")

    n_u = control_fom.shape[1]
    time_start = float(control_time[0])
    time_end = float(control_time[-1] + dt)
    time_edges = np.linspace(time_start, time_end, control_time.size + 1)
    control_max = max(
        float(np.max(np.abs(control_fom))),
        float(np.max(np.abs(control_rom))),
    )
    control_limit = max(1.0, 0.5 * np.ceil((control_max - 1e-8) / 0.5))
    control_error = control_fom - control_rom
    error_max = float(np.max(np.abs(control_error)))
    error_limit = max(0.5, 0.5 * np.ceil((error_max - 1e-8) / 0.5))

    with mpl.rc_context(PLOT_STYLE):
        fig, axs = plt.subplots(3, 1, figsize=(7.5, 6.2), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.15, right=0.97, bottom=0.18, top=0.98, hspace=0.16)

        control_image = None
        for ax, panel_label, control in zip(
            axs[:2],
            (
                r"$\bm{u}_{\mathrm{FOM}}^{\star}$",
                r"$\bm{u}_{\mathrm{ROM}}^{\star}$",
            ),
            (control_fom, control_rom),
        ):
            control_image = plot_control_field(ax, time_edges, control, "coolwarm", control_limit)
            ax.set_ylabel(panel_label, labelpad=12)

        error_image = plot_control_field(axs[2], time_edges, control_error, ERROR_CMAP, error_limit)
        axs[2].set_ylabel(r"$\bm{e}_{\bm{u}}$", labelpad=12)

        for ax in axs:
            ax.set_yticks(np.arange(1, n_u + 1))
            ax.set_yticklabels([rf"$a_{{{index}}}$" for index in range(1, n_u + 1)])
            ax.tick_params(axis="both", which="major", length=4, width=0.8, color="0.25")
            for spine in ax.spines.values():
                spine.set_color("0.2")
                spine.set_linewidth(0.8)

        for ax in axs[:-1]:
            ax.tick_params(axis="x", labelbottom=False)
        axs[-1].set_xlim(time_start, time_end)
        axs[-1].set_xlabel(r"$t$", labelpad=8)
        axs[-1].xaxis.set_major_locator(MultipleLocator(5.0))
        axs[-1].xaxis.set_minor_locator(MultipleLocator(1.0))
        axs[-1].tick_params(axis="x", which="minor", length=3, width=0.6, color="0.35")

        add_horizontal_colorbar(fig, control_image, (0.18, 0.045, 0.30, 0.015), control_limit)
        add_horizontal_colorbar(fig, error_image, (0.59, 0.045, 0.30, 0.015), error_limit)

        fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)


def plot_state_field_comparison(
    time: np.ndarray,
    space_grid: np.ndarray,
    state_fom_fom: np.ndarray,
    state_fom_rom: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    time = np.asarray(time, dtype=np.float64).reshape(-1)
    space_grid = np.asarray(space_grid, dtype=np.float64).reshape(-1)
    state_fom_fom = np.asarray(state_fom_fom, dtype=np.float64)
    state_fom_rom = np.asarray(state_fom_rom, dtype=np.float64)
    expected_shape = (time.size, space_grid.size)
    if state_fom_fom.shape != expected_shape or state_fom_rom.shape != expected_shape:
        raise ValueError(
            f"Expected both state fields to have shape {expected_shape}. "
            f"Got {state_fom_fom.shape} and {state_fom_rom.shape}."
        )

    state_error = state_fom_fom - state_fom_rom
    state_max = max(
        float(np.max(np.abs(state_fom_fom))),
        float(np.max(np.abs(state_fom_rom))),
    )
    state_limit = max(0.5, 0.5 * np.ceil(state_max / 0.5))
    error_max = float(np.max(np.abs(state_error)))
    error_limit = max(0.2, 0.2 * np.ceil(error_max / 0.2))

    state_fill_levels = np.linspace(-state_limit, state_limit, 31)
    error_fill_levels = np.linspace(-error_limit, error_limit, 31)
    error_contour_levels = np.linspace(-error_limit, error_limit, 9)
    time_mesh, space_mesh = np.meshgrid(time, space_grid)

    with mpl.rc_context(PLOT_STYLE):
        fig, axs = plt.subplots(3, 1, figsize=(7.5, 6.2), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.12, right=0.97, bottom=0.18, top=0.98, hspace=0.16)

        state_image = None
        for ax, panel_label, state in zip(
            axs[:2],
            (
                r"$\bm{x}_{\mathrm{FOM}}\bigl(\bm{u}_{\mathrm{FOM}}^{\star}\bigr)$",
                r"$\bm{x}_{\mathrm{FOM}}\bigl(\bm{u}_{\mathrm{ROM}}^{\star}\bigr)$",
            ),
            (state_fom_fom, state_fom_rom),
        ):
            state_image = ax.contourf(
                time_mesh,
                space_mesh,
                state.T,
                levels=state_fill_levels,
                cmap="RdBu_r",
            )
            ax.set_ylabel(panel_label, labelpad=8)

        error_image = axs[2].contourf(
            time_mesh,
            space_mesh,
            state_error.T,
            levels=error_fill_levels,
            cmap=ERROR_CMAP,
        )
        axs[2].contour(
            time_mesh,
            space_mesh,
            state_error.T,
            levels=error_contour_levels,
            colors="0.15",
            linewidths=0.6,
            linestyles=[
                "dashed" if level < 0.0 else "solid"
                for level in error_contour_levels
            ],
            alpha=0.6,
        )
        axs[2].set_ylabel(r"$\bm{e}_{\bm{x}}$", labelpad=8)

        for ax in axs:
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.tick_params(axis="x", which="major", length=4, width=0.8, color="0.25")
            for spine in ax.spines.values():
                spine.set_color("0.2")
                spine.set_linewidth(0.8)
        for ax in axs[:-1]:
            ax.tick_params(axis="x", labelbottom=False)
        axs[-1].set_xlim(float(time[0]), float(time[-1]))
        axs[-1].set_xlabel(r"$t$", labelpad=8)
        axs[-1].xaxis.set_major_locator(MultipleLocator(5.0))
        axs[-1].xaxis.set_minor_locator(MultipleLocator(1.0))
        axs[-1].tick_params(axis="x", which="minor", length=3, width=0.6, color="0.35")

        add_horizontal_colorbar(fig, state_image, (0.18, 0.045, 0.30, 0.015), state_limit)
        add_horizontal_colorbar(fig, error_image, (0.59, 0.045, 0.30, 0.015), error_limit)

        fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)


def plot_fom_rom_state_and_control(
    time: np.ndarray,
    space_grid: np.ndarray,
    state_fom_fom: np.ndarray,
    state_fom_rom: np.ndarray,
    control_time: np.ndarray,
    dt: float,
    control_fom: np.ndarray,
    control_rom: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    time = np.asarray(time, dtype=np.float64).reshape(-1)
    space_grid = np.asarray(space_grid, dtype=np.float64).reshape(-1)
    state_fom_fom = np.asarray(state_fom_fom, dtype=np.float64)
    state_fom_rom = np.asarray(state_fom_rom, dtype=np.float64)
    control_time = np.asarray(control_time, dtype=np.float64).reshape(-1)
    control_fom = np.asarray(control_fom, dtype=np.float64)
    control_rom = np.asarray(control_rom, dtype=np.float64)

    expected_state_shape = (time.size, space_grid.size)
    if (
        state_fom_fom.shape != expected_state_shape
        or state_fom_rom.shape != expected_state_shape
    ):
        raise ValueError(
            f"Expected both state fields to have shape {expected_state_shape}. "
            f"Got {state_fom_fom.shape} and {state_fom_rom.shape}."
        )
    if control_fom.shape != control_rom.shape:
        raise ValueError("The FOM and ROM controls must have the same shape.")
    if control_rom.ndim != 2 or control_rom.shape[0] != control_time.size:
        raise ValueError("The control time grid does not match the ROM control trajectory.")

    time_start = float(time[0])
    time_end = float(time[-1])
    control_end = float(control_time[-1] + dt)
    if (
        not np.isclose(control_time[0], time_start)
        or not np.isclose(control_end, time_end)
    ):
        raise ValueError("The state and control time grids cover different intervals.")
    control_edges = np.linspace(time_start, time_end, control_time.size + 1)

    state_max = max(
        float(np.max(np.abs(state_fom_fom))),
        float(np.max(np.abs(state_fom_rom))),
    )
    state_limit = max(0.5, 0.5 * np.ceil(state_max / 0.5))
    state_fill_levels = np.linspace(-state_limit, state_limit, 31)

    control_max = max(
        float(np.max(np.abs(control_fom))),
        float(np.max(np.abs(control_rom))),
    )
    control_limit = max(1.0, 0.5 * np.ceil((control_max - 1e-8) / 0.5))

    time_mesh, space_mesh = np.meshgrid(time, space_grid)
    n_u = control_rom.shape[1]

    with mpl.rc_context(PLOT_STYLE):
        fig, axs = plt.subplots(2, 1, figsize=(7.5, 4.5), sharex=True)
        fig.subplots_adjust(
            left=0.15,
            right=0.97,
            bottom=0.22,
            top=0.98,
            hspace=0.16,
        )

        state_image = axs[0].contourf(
            time_mesh,
            space_mesh,
            state_fom_rom.T,
            levels=state_fill_levels,
            cmap="RdBu_r",
        )
        axs[0].set_ylabel(
            r"$\bm{x}_{\mathrm{FOM}}\bigl(\bm{u}_{\mathrm{ROM}}^{\star}\bigr)$",
            labelpad=8,
        )
        axs[0].tick_params(axis="y", left=False, labelleft=False)

        control_image = plot_control_field(
            axs[1], control_edges, control_rom, "coolwarm", control_limit,
        )
        axs[1].set_ylabel(r"$\bm{u}_{\mathrm{ROM}}^{\star}$", labelpad=12)
        axs[1].set_yticks(np.arange(1, n_u + 1))
        axs[1].set_yticklabels(
            [rf"$a_{{{index}}}$" for index in range(1, n_u + 1)]
        )

        axs[0].tick_params(axis="x", labelbottom=False)
        axs[1].set_xlim(time_start, time_end)
        axs[1].set_xlabel(r"$t$", labelpad=8)
        axs[1].xaxis.set_major_locator(MultipleLocator(5.0))
        axs[1].xaxis.set_minor_locator(MultipleLocator(1.0))

        for ax in axs:
            ax.tick_params(
                axis="both",
                which="major",
                length=4,
                width=0.8,
                color="0.25",
            )
            ax.tick_params(
                axis="x",
                which="minor",
                length=3,
                width=0.6,
                color="0.35",
            )
            for spine in ax.spines.values():
                spine.set_color("0.2")
                spine.set_linewidth(0.8)

        add_horizontal_colorbar(fig, state_image, (0.18, 0.055, 0.30, 0.015), state_limit)
        add_horizontal_colorbar(fig, control_image, (0.59, 0.055, 0.30, 0.015), control_limit)

        fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)


# --- Script entry point ---
def main() -> None:
    # Load the matching experiments before computing any comparisons.
    fom_fom = load_fom_fom(resolve_path(FOM_FOM_RESULT))
    fom_rom_results = [load_fom_rom(resolve_path(path)) for path in FOM_ROM_RESULTS]
    for fom_rom in fom_rom_results:
        validate_results(fom_fom, fom_rom)

    latent_dimensions = [int(result["n_z"]) for result in fom_rom_results]
    if len(set(latent_dimensions)) != len(latent_dimensions):
        raise ValueError("FOM_ROM_RESULTS contains duplicate latent dimensions.")
    fom_rom_results.sort(key=lambda result: int(result["n_z"]), reverse=True)
    result_nz40 = next((result for result in fom_rom_results if result["n_z"] == 40), None)
    if result_nz40 is None:
        raise ValueError("The detailed figures require an n_z=40 result in FOM_ROM_RESULTS.")

    space_grid = KSESystem().x
    initial_state = np.asarray(fom_fom["x0"])
    if space_grid.size != initial_state.size:
        raise ValueError(
            f"The spatial grid has {space_grid.size} points. "
            f"The initial state has {initial_state.size} entries."
        )

    # Reuse the validated FOM arrays across the overview and detail figures.
    time = np.asarray(fom_fom["time"], dtype=np.float64)
    state_fom = np.asarray(fom_fom["state"], dtype=np.float64)
    control_fom = np.asarray(fom_fom["control"], dtype=np.float64)
    control_time = np.asarray(fom_fom["control_time"], dtype=np.float64)
    dt = float(fom_fom["dt"])

    rmse_fom_fom = tracking_rmse(state_fom, np.asarray(fom_fom["reference"]))
    fom_rom_curves = [
        (
            int(fom_rom["n_z"]),
            tracking_rmse(
                np.asarray(fom_rom["state"]), np.asarray(fom_rom["reference"])
            ),
        )
        for fom_rom in fom_rom_results
    ]

    # Export the final tracking error for each full-order trajectory.
    with TERMINAL_RMSE_OUT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("n_z", "terminal_state_rmse_x"))
        writer.writerow(("FOM", float(rmse_fom_fom[-1])))
        writer.writerows((n_z, float(rmse[-1])) for n_z, rmse in fom_rom_curves)

    control_curves = [
        (
            int(fom_rom["n_z"]),
            control_rmse(control_fom, np.asarray(fom_rom["control"], dtype=np.float64)),
        )
        for fom_rom in fom_rom_results
    ]
    final_fom_rom = [
        (int(result["n_z"]), np.asarray(result["state"], dtype=np.float64)[-1])
        for result in fom_rom_results
    ]

    plot_control_rmse(control_time, control_curves, REPO_ROOT / CONTROL_OUT_PATH)
    plot_rmse_and_final_profile(
        time,
        rmse_fom_fom,
        fom_rom_curves,
        space_grid,
        initial_state,
        state_fom[-1],
        final_fom_rom,
        REPO_ROOT / COMBINED_OUT_PATH,
    )

    # Compare the time histories of the FOM and the n_z=40 ROM MPC run.
    state_rom = np.asarray(result_nz40["state"], dtype=np.float64)
    control_rom = np.asarray(result_nz40["control"], dtype=np.float64)
    plot_control_comparison(
        control_time, dt, control_fom, control_rom, REPO_ROOT / CONTROL_COMPARE_OUT_PATH,
    )
    plot_state_field_comparison(
        time, space_grid, state_fom, state_rom, REPO_ROOT / STATE_COMPARE_OUT_PATH,
    )
    plot_fom_rom_state_and_control(
        time, space_grid, state_fom, state_rom, control_time, dt,
        control_fom, control_rom, REPO_ROOT / STATE_CONTROL_OUT_PATH,
    )

    print_checkpoint_summary(
        "OCP Control Comparison",
        (result["checkpoint_row"] for result in fom_rom_results),
        REPO_ROOT,
    )


if __name__ == "__main__":
    main()
