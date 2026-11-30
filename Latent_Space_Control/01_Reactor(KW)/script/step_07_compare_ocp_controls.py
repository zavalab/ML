from __future__ import annotations

# --- Imports and project paths ---
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

try:
    from scipy.interpolate import PchipInterpolator
except ImportError:
    PchipInterpolator = None

from script.step_01_generate_data import Reactor
from src.utils import print_checkpoint_summary, saved_checkpoint_row

# --- Comparison settings ---
ROM_OCP_RESULT = "ocp_solutions/ocp_reactor_nz1.npz"
FOM_OCP_RESULT = "ocp_solutions/fom_ocp_reactor.npz"
OUT_DIR = REPO_ROOT / "fig" / "OCP_compare"
OUT_NAME = "ca_and_controls_rom_fom"
PLOT_SMOOTH_CONTROLS = False  # Smooth the plotted inputs only.

TEX_BIN = Path("/Library/TeX/texbin")
if TEX_BIN.is_dir() and str(TEX_BIN) not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = f"{TEX_BIN}{os.pathsep}{os.environ.get('PATH', '')}"

# Fixed reactor feed concentration, flow rate, and feed temperature.
FOM_CA0 = 4.0
FOM_F = 5.0
FOM_TR0 = 300.0


# --- OCP result files ---
def load_ocp_result(filename: str, *, include_rom_states: bool = False) -> dict:
    """Read the optimal controls and the data needed to replay them on the reactor."""
    path = REPO_ROOT / Path(filename).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"OCP result file not found: {path}")
    if path.suffix != ".npz":
        raise ValueError(f"Expected an OCP result in .npz format. Got {path}.")

    with np.load(path, allow_pickle=False) as payload:
        required = {"u_opt_phys", "x0", "dt", "t_final"}
        if include_rom_states:
            # Earlier solutions stored the concentration in the first entry of x_ref.
            reference_key = "ca_ref" if "ca_ref" in payload else "x_ref"
            required.update(("x_opt_phys", reference_key))
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"Missing required fields in {path}: {missing}")

        result = {
            "u": np.asarray(payload["u_opt_phys"], dtype=np.float64),
            "x0": np.asarray(payload["x0"], dtype=np.float64).reshape(-1),
            "dt": float(payload["dt"].flat[0]),
            "t_final": float(payload["t_final"].flat[0]),
        }
        if include_rom_states:
            states = np.asarray(payload["x_opt_phys"], dtype=np.float64)
            result["x_rom"] = states
            result["time_rom"] = np.linspace(0.0, result["t_final"], len(states))
            result["ca_ref"] = float(payload[reference_key].flat[0])
            n_z = payload["z_opt"].shape[1] if "z_opt" in payload else None
            result["checkpoint_row"] = saved_checkpoint_row(payload, REPO_ROOT, n_z)
    return result


def validate_compatible(rom: dict, fom: dict) -> None:
    if rom["u"].ndim != 2 or fom["u"].ndim != 2:
        raise ValueError("Control trajectories must be two-dimensional.")
    if rom["u"].shape[1] != 1 or fom["u"].shape[1] != 1:
        raise ValueError("Expected a single reactor heat input with shape (N, 1).")
    if not np.allclose(rom["x0"], fom["x0"], rtol=0.0, atol=1e-7):
        raise ValueError("The ROM and FOM solutions use different initial states.")
    if not np.isclose(rom["dt"], fom["dt"], rtol=0.0, atol=1e-12):
        raise ValueError("The ROM and FOM solutions use different sampling intervals.")
    if not np.isclose(rom["t_final"], fom["t_final"], rtol=0.0, atol=1e-12):
        raise ValueError("The ROM and FOM solutions use different time horizons.")


# --- Control time grid and full-order simulation ---
def control_step_data(u_traj: np.ndarray, t_final: float) -> tuple[np.ndarray, np.ndarray]:
    t_u = np.linspace(0.0, t_final, num=u_traj.shape[0] + 1, endpoint=True, dtype=np.float64)
    q_step = np.concatenate([u_traj[:, 0], u_traj[-1:, 0]])
    return t_u, q_step


def simulate_fom_with_control(x0: np.ndarray, u_traj: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Replay the piecewise-constant optimal heat input from the shared initial state."""
    t_final = u_traj.shape[0] * dt
    t_u, q_traj = control_step_data(u_traj, t_final)

    controls = {
        "t": t_u,
        "Q": q_traj,
        "CA0": np.full(t_u.shape, FOM_CA0, dtype=np.float64),
        "F": np.full(t_u.shape, FOM_F, dtype=np.float64),
        "Tr0": np.full(t_u.shape, FOM_TR0, dtype=np.float64),
    }

    reactor = Reactor(tsim=t_final)
    time_fom, x_fom, _ = reactor.simulateModel(np.asarray(x0, dtype=np.float64).tolist(), controls, ts=dt)
    return np.asarray(time_fom, dtype=np.float64), np.asarray(x_fom[:, :2], dtype=np.float64)


# --- Comparison figure ---
def rounded_axis_limits(values: np.ndarray, major_tick: float) -> tuple[float, float]:
    """Round the axis limits outward to the nearest major ticks."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    lower = np.floor(finite.min() / major_tick) * major_tick
    upper = np.ceil(finite.max() / major_tick) * major_tick
    if lower == upper:
        lower -= major_tick
        upper += major_tick
    return lower, upper


def control_smooth_data(u_traj: np.ndarray, t_final: float, points_per_step: int = 8) -> tuple[np.ndarray, np.ndarray]:
    t_step, q_step = control_step_data(u_traj, t_final)
    n_points = max(int(u_traj.shape[0]) * int(points_per_step) + 1, t_step.shape[0])
    t_smooth = np.linspace(0.0, t_final, num=n_points, endpoint=True, dtype=np.float64)

    if PchipInterpolator is not None:
        q_smooth = PchipInterpolator(t_step, q_step)(t_smooth)
    else:
        q_smooth = np.interp(t_smooth, t_step, q_step)

    return t_smooth, np.asarray(q_smooth, dtype=np.float64)


def plot_comparison(
    time_rom_fom: np.ndarray,
    x_rom_fom: np.ndarray,
    time_rom: np.ndarray,
    x_rom: np.ndarray,
    time_fom: np.ndarray,
    x_fom: np.ndarray,
    u_rom: np.ndarray,
    u_fom: np.ndarray,
    ca_ref: float,
    t_final: float,
    out_dir: Path,
) -> Path:
    """Save the two-panel comparison as a vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{OUT_NAME}.pdf"

    control_data = control_smooth_data if PLOT_SMOOTH_CONTROLS else control_step_data
    t_u_rom, q_rom = control_data(u_rom, t_final)
    t_u_fom, q_fom = control_data(u_fom, t_final)
    drawstyle = "default" if PLOT_SMOOTH_CONTROLS else "steps-post"

    style = {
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

    color_fom = "#3B6EA5"
    color_rom = "#2B2B2B"
    color_rom_eval = "#8C8C8C"
    color_ref = "#B24A3A"

    x_major_tick = 0.2
    ca_major_tick = 0.1
    q_major_tick = 500.0

    with mpl.rc_context(style):
        fig, (ax_ca, ax_u) = plt.subplots(
            2,
            1,
            figsize=(7.5, 5.2),
            sharex=True,
            gridspec_kw={"height_ratios": [2.0, 1.0]},
        )

        ax_ca.plot(
            time_fom,
            x_fom[:, 0],
            color=color_fom,
            linestyle="-",
            linewidth=2.0,
            label=r"$\bm{x}_{\mathrm{FOM}}(\bm{u}^{\star}_{\mathrm{FOM}})$",
        )
        ax_ca.plot(
            time_rom_fom,
            x_rom_fom[:, 0],
            color=color_rom,
            linestyle="--",
            linewidth=1.8,
            label=r"$\bm{x}_{\mathrm{FOM}}(\bm{u}^{\star}_{\mathrm{ROM}})$",
        )
        ax_ca.plot(
            time_rom,
            x_rom[:, 0],
            color=color_rom_eval,
            linestyle=":",
            linewidth=1.6,
            label=r"$\bm{x}_{\mathrm{ROM}}(\bm{u}^{\star}_{\mathrm{ROM}})$",
        )
        ax_ca.axhline(
            ca_ref,
            color=color_ref,
            linestyle="-.",
            linewidth=1.6,
            label=r"$C_{\mathrm{A},\mathrm{ref}}$",
        )
        ax_ca.set_ylabel(r"$C_{\mathrm{A}}\;[\mathrm{kmol\,m^{-3}}]$", labelpad=8)
        ax_ca.legend(loc="best", frameon=False)

        ax_u.plot(
            t_u_fom,
            q_fom,
            drawstyle=drawstyle,
            color=color_fom,
            linestyle="-",
            linewidth=2.0,
            label=r"$\bm{u}^{\star}_{\mathrm{FOM}}$",
        )
        ax_u.plot(
            t_u_rom,
            q_rom,
            drawstyle=drawstyle,
            color=color_rom,
            linestyle="--",
            linewidth=1.8,
            label=r"$\bm{u}^{\star}_{\mathrm{ROM}}$",
        )
        ax_u.set_ylabel(r"$\dot{Q}\;[\mathrm{kJ\,h^{-1}}]$", labelpad=8)
        ax_u.set_xlabel(r"$t\;[\mathrm{h}]$", labelpad=8)
        ax_u.legend(loc="best", frameon=False)

        ca_values = np.concatenate((x_fom[:, 0], x_rom_fom[:, 0], x_rom[:, 0], np.asarray([ca_ref])))
        q_values = np.concatenate((q_fom, q_rom))
        for ax, values, tick in ((ax_ca, ca_values, ca_major_tick), (ax_u, q_values, q_major_tick)):
            ax.set_ylim(*rounded_axis_limits(values, tick))
            ax.yaxis.set_major_locator(MultipleLocator(tick))
            ax.yaxis.set_minor_locator(MultipleLocator(tick / 2.0))

        for ax in (ax_ca, ax_u):
            ax.set_xlim(0.0, t_final)
            ax.xaxis.set_major_locator(MultipleLocator(x_major_tick))
            ax.xaxis.set_minor_locator(MultipleLocator(x_major_tick / 2.0))
            ax.grid(True, which="major", color="0.86", linewidth=0.8, alpha=0.65)
            ax.grid(True, which="minor", color="0.93", linewidth=0.5, alpha=0.55)
            ax.minorticks_on()
            ax.tick_params(axis="both", which="major", length=5, width=0.8, color="0.25")
            ax.tick_params(axis="both", which="minor", length=3, width=0.6, color="0.35")
            for spine in ax.spines.values():
                spine.set_color("0.2")
                spine.set_linewidth(0.8)

        fig.align_ylabels((ax_ca, ax_u))
        fig.tight_layout(pad=1.0)
        fig.savefig(pdf_path, bbox_inches="tight", transparent=True)
        plt.close(fig)

    return pdf_path


# --- Script entry point ---
def main() -> None:
    rom = load_ocp_result(ROM_OCP_RESULT, include_rom_states=True)
    fom = load_ocp_result(FOM_OCP_RESULT)
    validate_compatible(rom, fom)

    x0_common = fom["x0"]
    time_rom_fom, x_rom_fom = simulate_fom_with_control(x0_common, rom["u"], rom["dt"])
    time_fom, x_fom = simulate_fom_with_control(x0_common, fom["u"], fom["dt"])
    plot_comparison(
        time_rom_fom=time_rom_fom,
        x_rom_fom=x_rom_fom,
        time_rom=rom["time_rom"],
        x_rom=rom["x_rom"],
        time_fom=time_fom,
        x_fom=x_fom,
        u_rom=rom["u"],
        u_fom=fom["u"],
        ca_ref=rom["ca_ref"],
        t_final=rom["t_final"],
        out_dir=OUT_DIR,
    )

    print_checkpoint_summary("OCP Control Comparison", [rom["checkpoint_row"]], REPO_ROOT)


if __name__ == "__main__":
    main()
