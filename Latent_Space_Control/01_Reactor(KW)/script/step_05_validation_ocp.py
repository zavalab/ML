from __future__ import annotations

# --- Imports and project paths ---
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from script.step_01_generate_data import Reactor
from src.utils import load_rom, print_checkpoint_summary, rollout_model


# --- Validation settings ---
# Leave OCP_RESULT empty to validate the most recent reactor ROM solution.
OCP_RESULT = "ocp_solutions/ocp_reactor_nz1.npz"

# Fixed feed concentration, flow rate, and feed temperature for the FOM.
FOM_CA0 = 4.0
FOM_F = 5.0
FOM_TR0 = 300.0


# --- OCP solution and checkpoint metadata ---
def resolve_ocp_result_path() -> Path:
    if OCP_RESULT:
        path = REPO_ROOT / Path(OCP_RESULT).expanduser()
        if path.suffix != ".npz":
            raise ValueError(f"OCP_RESULT must point to a .npz file produced by step_04_run_ocp.py. Got {path}.")
        if not path.is_file():
            raise FileNotFoundError(f"OCP result file not found: {path}")
        return path

    solutions_dir = REPO_ROOT / "ocp_solutions"
    latest = max(solutions_dir.glob("ocp_reactor_nz*.npz"), key=lambda p: p.stat().st_mtime, default=None)
    if latest is None:
        raise FileNotFoundError(f"No reactor ROM solution found in {solutions_dir}. Run step_04_run_ocp.py first.")
    return latest


def load_ocp_result(path: Path) -> dict:
    """Read the saved control sequence and the settings needed to replay it."""
    with np.load(path, allow_pickle=False) as data:
        # Earlier solutions stored the concentration in the first entry of x_ref.
        reference_key = "ca_ref" if "ca_ref" in data else "x_ref"
        required = ("u_opt_phys", "x0", "dt", "checkpoint_used", reference_key)
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Missing required fields in {path}: {', '.join(missing)}")

        u = np.asarray(data["u_opt_phys"], dtype=np.float32)
        if u.ndim != 2 or u.shape[0] == 0:
            raise ValueError(f"u_opt_phys must have shape (N, n_u) with at least one interval. Got {u.shape}.")
        dt = float(data["dt"].item())
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"Expected a positive, finite sampling interval. Got {dt}.")

        checkpoint = data["checkpoint_used"].item()
        if isinstance(checkpoint, bytes):
            checkpoint = checkpoint.decode("utf-8", errors="replace")
        return {
            "u_traj": u,
            "x0": np.asarray(data["x0"], dtype=np.float32).reshape(1, -1),
            "ca_ref": float(data[reference_key].flat[0]),
            "dt": dt,
            "checkpoint_used": str(checkpoint),
        }


# --- Full-order simulation ---
def simulate_fom(
    x0: np.ndarray, u_traj: np.ndarray, dt: float, time_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the saved heat input to the physical reactor, holding it constant per interval."""
    control_times = time_grid.astype(np.float32)
    controls = {
        "t": control_times,
        "Q": np.append(u_traj[:, 0], u_traj[-1, 0]),
        "CA0": np.full_like(control_times, FOM_CA0),
        "F": np.full_like(control_times, FOM_F),
        "Tr0": np.full_like(control_times, FOM_TR0),
    }
    reactor = Reactor(tsim=time_grid[-1])
    times, states, _ = reactor.simulateModel(x0.ravel().tolist(), controls, ts=dt)
    return times, states[:, :x0.size]


# --- Validation figures ---
def plot_and_save(time_grid, x_rom, z_rom, t_fom, x_fom, heat, ca_ref, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    states_path = out_dir / "states_compare_koopman_fom_ocp.png"
    latent_path = out_dir / "latent_z_ocp.png"
    control_path = out_dir / "control_u_ocp.png"

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for i, (ax, label) in enumerate(zip(axes, ("Concentration (CA)", "Reactor temperature (Tr)"))):
        ax.plot(time_grid, x_rom[:, i], linewidth=2, label="Koopman ROM")
        ax.plot(t_fom, x_fom[:, i], "--", linewidth=2, label="FOM")
        if i == 0:
            ax.axhline(ca_ref, linestyle=":", color="tab:red", linewidth=2, label="Reference")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[-1].set(xlabel="Time (h)", xlim=(0, time_grid[-1]))
    fig.suptitle("Reactor states under optimal control")
    fig.tight_layout()
    fig.savefig(states_path, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(z_rom.shape[1], 1, figsize=(9, 6), sharex=True, squeeze=False)
    for i, ax in enumerate(axes[:, 0]):
        ax.plot(time_grid, z_rom[:, i], linewidth=2)
        ax.set_ylabel(f"$z_{{{i + 1}}}$")
        ax.grid(True, alpha=0.3)
    axes[-1, 0].set(xlabel="Time (h)", xlim=(0, time_grid[-1]))
    fig.suptitle("Latent state trajectory")
    fig.tight_layout()
    fig.savefig(latent_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.stairs(heat, time_grid, baseline=None, linewidth=2)
    ax.set(title="Optimal reactor control", xlabel="Time (h)", ylabel="Heat input (Q)", xlim=(0, time_grid[-1]))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(control_path, dpi=150)
    plt.close(fig)


# --- Script entry point ---
def main() -> None:
    result_path = resolve_ocp_result_path()
    result = load_ocp_result(result_path)
    model, opts, scaler_x, scaler_u, checkpoint = load_rom(REPO_ROOT, checkpoint=result["checkpoint_used"])

    x0, u_traj = result["x0"], result["u_traj"]
    if x0.size != opts["n_x"]:
        raise ValueError(f"The initial state must contain {opts['n_x']} values.")
    if u_traj.shape[1] != opts["n_u"]:
        raise ValueError(f"Expected {opts['n_u']} control channels. Got {u_traj.shape[1]}.")

    # Roll out the ROM in its training coordinates and convert predictions to physical units.
    scale_x, scale_u = opts["scale"]
    x0_model = scaler_x.transform(x0) if scale_x else x0
    u_model = scaler_u.transform(u_traj) if scale_u else u_traj
    x_model, z_rom = rollout_model(model, x0_model, u_model)
    x_rom = scaler_x.inverse_transform(x_model) if scale_x else x_model

    dt = result["dt"]
    time_grid = np.linspace(0.0, len(u_traj) * dt, len(u_traj) + 1)
    t_fom, x_fom = simulate_fom(x0, u_traj, dt, time_grid)
    plot_and_save(
        time_grid, x_rom, z_rom, t_fom, x_fom, u_traj[:, 0], result["ca_ref"], REPO_ROOT / "fig" / "ROM_ocp"
    )

    architecture = tuple(layer["nodes"] for layer in opts["encoder"]["layers"])
    print_checkpoint_summary("OCP Validation", [(checkpoint, opts["n_z"], architecture)], REPO_ROOT)


if __name__ == "__main__":
    main()
