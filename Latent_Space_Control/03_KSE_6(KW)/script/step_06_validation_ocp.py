from __future__ import annotations

# --- Imports and project paths ---
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from script.step_01_generate_data import KSESystem
from src.utils import print_checkpoint_summary, saved_checkpoint_row

# --- Validation settings ---
# Leave OCP_RESULT empty to use the latest KSE solution.
OCP_RESULT = "ocp_solutions/ocp_kse_zero_ref_nz40.npz"

# Internal time step for replaying the optimal control on the full-order model.
TS_FOM = 0.25


# --- OCP solution files ---
def resolve_ocp_result_path() -> Path:
    """Locate the configured OCP result or the most recent KSE solution."""
    if OCP_RESULT:
        result_path = REPO_ROOT / Path(OCP_RESULT).expanduser()
        if not result_path.exists():
            raise FileNotFoundError(f"OCP result file not found: {result_path}")
        return result_path

    solutions_dir = REPO_ROOT / "ocp_solutions"
    latest = max(
        solutions_dir.glob("ocp_kse_zero_ref_nz*.npz"),
        key=lambda path: path.stat().st_mtime,
        default=None,
    )
    if latest is None:
        raise FileNotFoundError(
            "No KSE solutions matching ocp_solutions/ocp_kse_zero_ref_nz*.npz were found. "
            "Run script/step_05_run_ocp.py first."
        )
    return latest


def load_ocp_result(result_path: Path, n_x: int, n_u: int) -> dict[str, object]:
    """Load the OCP solution and check the state and control dimensions."""
    required_keys = {
        "u_opt_phys",
        "x_opt_phys",
        "z_opt",
    }

    with np.load(result_path, allow_pickle=False) as payload:
        missing = sorted(required_keys.difference(payload.files))
        if missing:
            raise KeyError(f"Missing required fields in {result_path}: {missing}")

        u_traj = np.asarray(payload["u_opt_phys"], dtype=np.float64)
        x_rom = np.asarray(payload["x_opt_phys"], dtype=np.float64)
        z_traj = np.asarray(payload["z_opt"], dtype=np.float64)
        x0 = np.asarray(payload["x0"], dtype=np.float64) if "x0" in payload else x_rom[0]
        x_ref = np.asarray(payload["x_ref"], dtype=np.float64) if "x_ref" in payload else np.zeros(n_x)
        dt = float(np.asarray(payload["dt"]).item()) if "dt" in payload else 0.25
        n_z = z_traj.shape[1] if z_traj.ndim == 2 else None
        checkpoint_row = saved_checkpoint_row(payload, REPO_ROOT, n_z)

    if u_traj.ndim != 2 or u_traj.shape[1] != n_u:
        raise ValueError(f"Expected u_opt_phys with shape (N, {n_u}). Got {u_traj.shape}")
    if u_traj.shape[0] < 1:
        raise ValueError("The control sequence must contain at least one interval.")

    expected_state_shape = (u_traj.shape[0] + 1, n_x)
    if x_rom.shape != expected_state_shape:
        raise ValueError(f"Expected x_opt_phys with shape {expected_state_shape}. Got {x_rom.shape}")

    if z_traj.ndim != 2 or z_traj.shape[0] != x_rom.shape[0]:
        raise ValueError(
            f"Expected z_opt with shape (N+1, n_z) on the state time grid. Got {z_traj.shape}"
        )

    x0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    x_ref = np.asarray(x_ref, dtype=np.float64).reshape(-1)
    if x0.size != n_x:
        raise ValueError(f"Expected {n_x} initial state values. Got {x0.size}")
    if x_ref.size != n_x:
        raise ValueError(f"Expected {n_x} reference values. Got {x_ref.size}")

    return {
        "checkpoint_row": checkpoint_row,
        "u_opt_phys": u_traj,
        "x_opt_phys": x_rom,
        "z_opt": z_traj,
        "x0": x0,
        "x_ref": x_ref,
        "dt": dt,
    }


# --- Full-order simulation ---
def simulate_fom(fom: KSESystem, x0: np.ndarray, u_traj: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Replay the optimal control on the KSE full-order model from the saved initial state."""
    n_steps = int(u_traj.shape[0])
    t_final = float(n_steps * dt)
    control_times = np.linspace(0.0, t_final, num=n_steps, endpoint=False, dtype=np.float64)
    controls = {"t": control_times, "u": np.asarray(u_traj, dtype=np.float64)}
    time_fom, x_fom, _ = fom.simulateModel(np.asarray(x0, dtype=np.float64), controls, ts=TS_FOM)
    return np.asarray(time_fom, dtype=np.float64), np.asarray(x_fom, dtype=np.float64)


# --- Validation figures ---
def plot_state_comparison(
    x_fom: np.ndarray,
    time_fom: np.ndarray,
    x_rom: np.ndarray,
    time_rom: np.ndarray,
    space_grid: np.ndarray,
    out_path: Path,
) -> None:
    """Compare the FOM and ROM state fields under the same optimal control."""
    vmax = float(max(np.max(np.abs(x_fom)), np.max(np.abs(x_rom)), 1e-12))
    fill_levels = np.linspace(-vmax, vmax, 31)
    contour_levels = np.linspace(-vmax, vmax, 9)

    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True, sharey=True)
    image_handle = None
    for ax, title, x_history, time_grid in zip(
        axs,
        ("FOM under optimal control", "ROM under optimal control"),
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
    """Plot the spatial tracking RMSE and the optimal actuator inputs."""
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
    ax_rmse.set_title("Tracking RMSE under optimal control")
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
    ax_u.set_title("Optimal actuator inputs")
    ax_u.grid(True, alpha=0.3)
    ax_u.legend(ncol=min(4, u_step.shape[1]), loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_control_trajectory(u_traj: np.ndarray, dt: float, out_path: Path) -> None:
    """Plot the optimal control by actuator and time interval."""
    u_traj = np.asarray(u_traj, dtype=np.float64)
    t_final = float(u_traj.shape[0] * dt)
    vmax = float(max(np.max(np.abs(u_traj)), 1e-12))

    fig, ax = plt.subplots(figsize=(12, 3))
    image = ax.imshow(
        u_traj.T,
        cmap="coolwarm",
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(0.0, t_final, 0.5, u_traj.shape[1] + 0.5),
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_xlabel("Time")
    ax.set_yticks(np.arange(1, u_traj.shape[1] + 1))
    ax.set_yticklabels([rf"$a_{i}$" for i in range(1, u_traj.shape[1] + 1)])
    ax.set_title("Optimal control by actuator")
    cbar = fig.colorbar(image, ax=ax, pad=0.02, ticks=[-vmax, 0.0, vmax])
    cbar.set_label(r"$a_i$", rotation=0, labelpad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_latent_trajectory(z_traj: np.ndarray, dt: float, out_path: Path) -> None:
    """Plot the optimized latent state trajectory."""
    time_z = np.arange(z_traj.shape[0], dtype=np.float64) * dt

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time_z, z_traj, linewidth=0.9, alpha=0.65)
    ax.set_xlabel("Time")
    ax.set_ylabel("z")
    ax.set_title("Optimal latent state trajectory")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# --- Script entry point ---
def main() -> None:
    fom = KSESystem()
    result_path = resolve_ocp_result_path()
    result = load_ocp_result(result_path, fom.ns, fom.nu)

    u_traj = result["u_opt_phys"]
    x_rom = result["x_opt_phys"]
    z_traj = result["z_opt"]
    x0 = result["x0"]
    x_ref = result["x_ref"]
    dt = float(result["dt"])
    time_rom = np.arange(x_rom.shape[0], dtype=np.float64) * dt

    fom.tsim = u_traj.shape[0] * dt
    time_fom, x_fom = simulate_fom(fom, x0, u_traj, dt)

    out_dir = REPO_ROOT / "fig" / "OCP"
    out_dir.mkdir(parents=True, exist_ok=True)
    states_path = out_dir / "states_compare_ocp.png"
    norm_path = out_dir / "state_norm_ocp.png"
    control_path = out_dir / "control_ocp.png"
    latent_path = out_dir / "latent_z_ocp.png"

    plot_state_comparison(x_fom, time_fom, x_rom, time_rom, fom.x, states_path)
    plot_rmse_with_control(x_fom, time_fom, x_rom, time_rom, x_ref, u_traj, dt, norm_path)
    plot_control_trajectory(u_traj, dt, control_path)
    plot_latent_trajectory(z_traj, dt, latent_path)

    print_checkpoint_summary("KSE OCP Validation", [result["checkpoint_row"]], REPO_ROOT)


if __name__ == "__main__":
    main()
