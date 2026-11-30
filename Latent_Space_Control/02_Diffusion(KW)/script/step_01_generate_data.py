from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Limit threads per worker to avoid oversubscription.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csc_matrix, lil_matrix
from scipy.sparse.linalg import factorized

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import compute_num_steps

# --- Snapshot layout ---

CONTROL_SNAPSHOT_ROWS = 4
CONTROL_SNAPSHOT_COLS = 5
N_CONTROL_SNAPSHOTS = CONTROL_SNAPSHOT_ROWS * CONTROL_SNAPSHOT_COLS
CONTROL_DRAW_SIZE = 5
STATE_SNAPSHOT_ROWS = 4
STATE_SNAPSHOT_COLS = 5
N_STATE_SNAPSHOTS = STATE_SNAPSHOT_ROWS * STATE_SNAPSHOT_COLS


# --- Progress reporting ---


def print_trajectory_progress_header() -> str:
    header = f"{'traj':>4}  {'seed':>6}  {'simulation':>10}  {'saved':>8}"
    separator = "-" * len(header)
    print(header)
    print(separator)
    return separator


def print_trajectory_progress_row(traj_idx: int, seed: int) -> None:
    print(f"{traj_idx:>4}  {seed:>6}  {'ok':>10}  {'ok':>8}")


# --- Full-order model ---


class DiffusionSystem:
    """2D diffusion model with 36 point actuators and Dirichlet boundary conditions."""

    def __init__(
        self,
        tsim: float = 4000.0,
        nx: int = 71,
        ny: int = 71,
        lx: float = 40.0,
        ly: float = 40.0,
        alpha: float = 5.95,
        patch_slice: slice = slice(10, 60),
    ):
        self.tsim = float(tsim)
        self.nx = int(nx)
        self.ny = int(ny)
        self.lx = float(lx)
        self.ly = float(ly)
        self.alpha = float(alpha)
        self.patch_slice = patch_slice
        self.dx = self.lx / (self.nx - 1)
        self.dy = self.ly / (self.ny - 1)

        # Actuator coordinates use one-based MATLAB indexing.
        coord_1based = np.array([16, 24, 32, 38, 46, 55], dtype=np.int64)
        self.actuator_coords = tuple(int(v - 1) for v in coord_1based)
        self.nu = len(self.actuator_coords) ** 2

    @property
    def patch_shape(self) -> tuple[int, int]:
        return (
            self.patch_slice.stop - self.patch_slice.start,
            self.patch_slice.stop - self.patch_slice.start,
        )

    @property
    def ns(self) -> int:
        rows, cols = self.patch_shape
        return rows * cols

    def _solver_index(self, i: int, j: int) -> int:
        return j * self.nx + i

    def _grid_to_solver_vec(self, grid: np.ndarray) -> np.ndarray:
        return np.flipud(grid).T.reshape(-1, order="F")

    def _solver_vec_to_grid(self, vec: np.ndarray) -> np.ndarray:
        return np.flipud(vec.reshape((self.nx, self.ny), order="F").T)

    def _patch_from_grid(self, grid: np.ndarray) -> np.ndarray:
        return grid[self.patch_slice, self.patch_slice]

    def _control_to_grid(self, u: np.ndarray) -> np.ndarray:
        if u.shape != (self.nu,):
            raise ValueError(f"Each control vector must have shape ({self.nu},).")

        field = np.zeros((self.ny, self.nx), dtype=np.float64)
        idx = 0
        for row in self.actuator_coords:
            for col in self.actuator_coords:
                field[row, col] = float(u[idx])
                idx += 1
        return field

    def _build_system_matrix(self, dt: float) -> tuple[csc_matrix, np.ndarray]:
        fx = self.alpha * dt / self.dx**2
        fy = self.alpha * dt / self.dy**2
        n = self.nx * self.ny
        mat = lil_matrix((n, n), dtype=np.float64)
        boundary_mask = np.zeros(n, dtype=bool)

        for j in range(self.ny):
            for i in range(self.nx):
                p = self._solver_index(i, j)
                if i == 0 or i == self.nx - 1 or j == 0 or j == self.ny - 1:
                    mat[p, p] = 1.0
                    boundary_mask[p] = True
                    continue

                mat[p, self._solver_index(i, j - 1)] = -fy
                mat[p, self._solver_index(i - 1, j)] = -fx
                mat[p, p] = 1.0 + 2.0 * fx + 2.0 * fy
                mat[p, self._solver_index(i + 1, j)] = -fx
                mat[p, self._solver_index(i, j + 1)] = -fy

        return mat.tocsc(), boundary_mask

    def _normalize_initial_state(self, init_cond) -> np.ndarray:
        if init_cond is None:
            return np.zeros((self.ny, self.nx), dtype=np.float64)

        arr = np.asarray(init_cond, dtype=np.float64)
        if arr.shape == (self.ny, self.nx):
            return arr.copy()
        if arr.size == self.nx * self.ny:
            return arr.reshape((self.ny, self.nx)).copy()
        if arr.shape == self.patch_shape:
            state = np.zeros((self.ny, self.nx), dtype=np.float64)
            state[self.patch_slice, self.patch_slice] = arr
            return state
        if arr.size == self.ns:
            state = np.zeros((self.ny, self.nx), dtype=np.float64)
            state[self.patch_slice, self.patch_slice] = arr.reshape(self.patch_shape)
            return state
        raise ValueError(
            f"The initial condition must be the full field ({self.ny}, {self.nx}) "
            f"or the interior patch with {self.ns} states."
        )

    def simulateModel(self, initCond, ctr, ts: float = 1.0):
        ts = float(ts)
        if ts <= 0.0:
            raise ValueError("ts must be positive.")

        control_times = np.asarray(ctr["t"], dtype=np.float64)
        control_blocks = np.asarray(ctr["u"], dtype=np.float64)
        if control_blocks.ndim == 1:
            control_blocks = control_blocks.reshape(-1, self.nu)

        if control_blocks.shape[0] != control_times.shape[0]:
            raise ValueError("The number of control blocks must match the number of control times.")
        if control_blocks.shape[1] != self.nu:
            raise ValueError(f"Expected {self.nu} control inputs per block.")

        n_steps = compute_num_steps(self.tsim, ts)
        if control_times.shape[0] < 1:
            raise ValueError("At least one control block is required.")

        if control_times.shape[0] > 1:
            block_dt = np.diff(control_times)
            if not np.allclose(block_dt, block_dt[0]):
                raise ValueError("Control times must be evenly spaced.")
            control_hold = compute_num_steps(block_dt[0], ts)
        else:
            control_hold = n_steps

        if control_blocks.shape[0] * control_hold != n_steps:
            raise ValueError("The expanded control does not match the simulation horizon.")

        control_traj = np.repeat(control_blocks, control_hold, axis=0)

        state = self._normalize_initial_state(initCond)
        system_matrix, boundary_mask = self._build_system_matrix(ts)
        solve_linear_system = factorized(system_matrix)

        output = np.zeros((n_steps + 1, self.ns), dtype=np.float64)
        names = [f"x_{i:04d}" for i in range(1, self.ns + 1)]
        time_grid = np.linspace(0.0, self.tsim, num=n_steps + 1, endpoint=True, dtype=np.float64)
        output[0, :] = self._patch_from_grid(state).reshape(-1)

        for k in range(n_steps):
            rhs = self._grid_to_solver_vec(state)
            rhs[boundary_mask] = 0.0
            rhs += ts * self._grid_to_solver_vec(self._control_to_grid(control_traj[k]))
            next_state = solve_linear_system(rhs)
            state = self._solver_vec_to_grid(next_state)
            output[k + 1, :] = self._patch_from_grid(state).reshape(-1)

        return time_grid, output, names


# --- Diagnostic plots ---


def control_to_patch_field(fom: DiffusionSystem, u_block: np.ndarray) -> np.ndarray:
    """Map a control block onto the patch and draw each actuator as a square."""
    u_block = np.asarray(u_block, dtype=np.float64).reshape(-1)
    if u_block.shape != (fom.nu,):
        raise ValueError(f"Each control block must have shape ({fom.nu},). Got {u_block.shape}.")

    if CONTROL_DRAW_SIZE < 1 or CONTROL_DRAW_SIZE % 2 == 0:
        raise ValueError("CONTROL_DRAW_SIZE must be a positive odd integer.")

    patch = np.full(fom.patch_shape, np.nan, dtype=np.float64)
    radius = CONTROL_DRAW_SIZE // 2
    patch_start = fom.patch_slice.start
    patch_rows, patch_cols = fom.patch_shape

    idx = 0
    for row in fom.actuator_coords:
        for col in fom.actuator_coords:
            row_patch = row - patch_start
            col_patch = col - patch_start
            row_min = max(0, row_patch - radius)
            row_max = min(patch_rows, row_patch + radius + 1)
            col_min = max(0, col_patch - radius)
            col_max = min(patch_cols, col_patch + radius + 1)
            patch[row_min:row_max, col_min:col_max] = float(u_block[idx])
            idx += 1

    return patch


def plot_state_snapshots(x_history: np.ndarray, patch_shape: tuple[int, int], out_path: Path) -> None:
    indices = np.linspace(0, x_history.shape[0] - 1, num=N_STATE_SNAPSHOTS, dtype=int)
    fig, axes = plt.subplots(STATE_SNAPSHOT_ROWS, STATE_SNAPSHOT_COLS, figsize=(18, 14))
    axes = np.asarray(axes).reshape(-1)
    state_vmin = float(np.min(x_history))
    state_vmax = float(np.max(x_history))
    image_handle = None

    for ax, idx in zip(axes, indices):
        field = x_history[idx].reshape(patch_shape)
        image_handle = ax.imshow(
            field,
            cmap="inferno",
            origin="lower",
            vmin=state_vmin,
            vmax=state_vmax,
        )
        ax.set_title(f"Step {idx}")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("State snapshots")
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.97))
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(image_handle, cax=cbar_ax)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_control_snapshots(u_blocks: np.ndarray, fom: DiffusionSystem, out_path: Path) -> None:
    """Save control snapshots on the physical grid of the patch."""
    indices = np.linspace(0, u_blocks.shape[0] - 1, num=N_CONTROL_SNAPSHOTS, dtype=int)
    fig, axes = plt.subplots(CONTROL_SNAPSHOT_ROWS, CONTROL_SNAPSHOT_COLS, figsize=(18, 14))
    axes = np.asarray(axes)
    control_vmin = float(np.min(u_blocks))
    control_vmax = float(np.max(u_blocks))
    control_handle = None
    control_cmap = plt.get_cmap("coolwarm").copy()
    control_cmap.set_bad(color="white")

    for ax, idx in zip(axes.reshape(-1), indices):
        field = control_to_patch_field(fom, u_blocks[idx])
        ax.set_facecolor("white")
        control_handle = ax.imshow(
            field,
            cmap=control_cmap,
            origin="lower",
            vmin=control_vmin,
            vmax=control_vmax,
        )
        ax.set_title(f"Block {idx}")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Control snapshots")
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.97))
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(control_handle, cax=cbar_ax)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# --- Trajectory generation ---


def build_control_values(control_min: float, control_max: float, control_step: float) -> np.ndarray:
    """Build the allowed discrete control levels for each actuator."""
    if control_step <= 0.0:
        raise ValueError("CONTROL_STEP must be positive.")
    if control_min > control_max:
        raise ValueError("CONTROL_MIN must be less than or equal to CONTROL_MAX.")

    num_intervals = int(round((control_max - control_min) / control_step))
    if not np.isclose(
        control_min + num_intervals * control_step,
        control_max,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("CONTROL_MAX - CONTROL_MIN must be an integer multiple of CONTROL_STEP.")
    return control_min + control_step * np.arange(num_intervals + 1, dtype=np.float64)


def simulate_single_trajectory(
    ts: float,
    t_final: float,
    n_control_steps: int,
    n_fine_samples: int,
    control_repeat: int,
    save_indices: np.ndarray,
    control_values: np.ndarray,
    trajectory_seed: int,
):
    """Simulate a trajectory from the zero field using independent controls."""
    rng = np.random.default_rng(trajectory_seed)
    fom = DiffusionSystem(tsim=t_final)

    control_levels = rng.choice(
        control_values,
        size=(n_control_steps, fom.nu),
        replace=True,
    ).astype(np.float64)
    controls = {
        "t": np.linspace(0.0, t_final, num=n_control_steps, endpoint=False, dtype=np.float64),
        "u": control_levels,
    }

    x0 = np.zeros((fom.ny, fom.nx), dtype=np.float64)
    tim_fine, output_fine, _ = fom.simulateModel(x0, controls, ts=ts)

    expected_time = np.linspace(0.0, t_final, num=n_fine_samples, endpoint=True, dtype=np.float64)
    if not np.allclose(tim_fine, expected_time):
        raise ValueError("The time grid returned by the simulation does not match TS.")

    control_traj = np.repeat(control_levels, control_repeat, axis=0)
    if control_traj.shape[0] != n_fine_samples - 1:
        raise ValueError("The expanded control does not match the number of simulation steps.")

    control_samples_full = np.vstack([control_traj, control_traj[-1]])
    tim = tim_fine[save_indices]
    output = output_fine[save_indices, :]
    control_samples = control_samples_full[save_indices, :]

    return {
        "control_levels": control_levels,
        "output_fine": output_fine,
        "dataX": output.T,
        "dataU": np.vstack([tim.reshape(1, -1), control_samples.T]),
    }


def run_single_trajectory_job(
    traj_idx: int,
    ts: float,
    t_final: float,
    n_control_steps: int,
    n_fine_samples: int,
    control_repeat: int,
    save_indices: np.ndarray,
    control_values: np.ndarray,
    base_seed: int,
):
    trajectory_seed = base_seed + traj_idx
    trajectory = simulate_single_trajectory(
        ts=ts,
        t_final=t_final,
        n_control_steps=n_control_steps,
        n_fine_samples=n_fine_samples,
        control_repeat=control_repeat,
        save_indices=save_indices,
        control_values=control_values,
        trajectory_seed=trajectory_seed,
    )
    return traj_idx, trajectory_seed, trajectory


# --- Script entry point ---


if __name__ == "__main__":
    # Experiment settings
    TS = 1.0                           # FOM solver time step.
    DT = 25.0                          # Duration of each control block.
    DT_SAVE = 1.0                      # Time between saved snapshots.
    T_FINAL = 500.0                    # Duration of each trajectory.
    N_TRAJECTORIES = 100               # Number of independent trajectories.

    CONTROL_MIN = -4.5                 # Lowest permitted level per actuator.
    CONTROL_MAX = 4.5                  # Highest permitted level per actuator.
    CONTROL_STEP = 1.0                 # Spacing between discrete control levels.

    BASE_SEED = 42                     # Trajectory i uses BASE_SEED + i.

    # Configuration validation and time grids
    if N_TRAJECTORIES < 1:
        raise ValueError("N_TRAJECTORIES must be at least 1.")

    # Leave one logical CPU free when possible. Windows supports up to 61 workers.
    MAX_WORKERS = max(1, min(61, N_TRAJECTORIES, (os.cpu_count() or 1) - 1))

    N_CONTROL_STEPS = compute_num_steps(T_FINAL, DT)
    N_FINE_SAMPLES = compute_num_steps(T_FINAL, TS) + 1
    N_SAVED_SAMPLES = compute_num_steps(T_FINAL, DT_SAVE) + 1
    CONTROL_REPEAT = compute_num_steps(DT, TS)
    SAVE_REPEAT = compute_num_steps(DT_SAVE, TS)
    SAVE_INDICES = np.arange(0, N_FINE_SAMPLES, SAVE_REPEAT, dtype=np.int64)
    CONTROL_VALUES = build_control_values(CONTROL_MIN, CONTROL_MAX, CONTROL_STEP)

    if SAVE_INDICES.shape[0] != N_SAVED_SAMPLES:
        raise ValueError("The snapshot time grid does not match DT_SAVE.")
    if SAVE_INDICES[-1] != N_FINE_SAMPLES - 1:
        raise ValueError("The simulation horizon must be an integer multiple of DT_SAVE.")
    if N_CONTROL_STEPS * CONTROL_REPEAT != N_FINE_SAMPLES - 1:
        raise ValueError("The control time grid does not match TS.")

    # Parallel simulation and HDF5 output
    reference_fom = DiffusionSystem(tsim=T_FINAL)
    ns = reference_fom.ns
    nu = reference_fom.nu

    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / "data_FOM.h5"
    first_plot_data = None

    progress_separator = print_trajectory_progress_header()
    with h5py.File(data_path, "w") as hf:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = (
                executor.submit(
                    run_single_trajectory_job,
                    traj_idx,
                    TS,
                    T_FINAL,
                    N_CONTROL_STEPS,
                    N_FINE_SAMPLES,
                    CONTROL_REPEAT,
                    SAVE_INDICES,
                    CONTROL_VALUES,
                    BASE_SEED,
                )
                for traj_idx in range(N_TRAJECTORIES)
            )

            for future in as_completed(futures):
                traj_idx, trajectory_seed, trajectory = future.result()
                scenario_group = hf.create_group(f"scenario_{traj_idx:03d}")
                scenario_group.create_dataset(
                    "x_t",
                    (ns, N_SAVED_SAMPLES),
                    dtype="f",
                    data=trajectory["dataX"],
                    compression="lzf",
                )
                scenario_group.create_dataset(
                    "u_t",
                    (nu + 1, N_SAVED_SAMPLES),
                    dtype="f",
                    data=trajectory["dataU"],
                    compression="lzf",
                )

                print_trajectory_progress_row(traj_idx, trajectory_seed)

                if first_plot_data is None:
                    first_plot_data = trajectory

    print(progress_separator)

    # Diagnostic figures
    fig_dir = REPO_ROOT / "fig" / "FOM"
    fig_dir.mkdir(parents=True, exist_ok=True)
    states_path = fig_dir / "states.png"
    control_path = fig_dir / "control.png"

    plot_state_snapshots(first_plot_data["output_fine"], reference_fom.patch_shape, states_path)
    plot_control_snapshots(first_plot_data["control_levels"], reference_fom, control_path)
