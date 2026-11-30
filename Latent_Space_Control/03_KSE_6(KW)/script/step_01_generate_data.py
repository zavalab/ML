from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# Limit threads per worker to avoid oversubscription.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


# --- Utilities and progress reporting ---


def compute_num_steps(total_time: float, step: float) -> int:
    total_time = float(total_time)
    step = float(step)
    if total_time < 0.0:
        raise ValueError("total_time must be nonnegative.")
    if step <= 0.0:
        raise ValueError("step must be positive.")

    steps = int(round(total_time / step))
    if not np.isclose(steps * step, total_time, rtol=0.0, atol=1e-10 * max(1.0, abs(total_time))):
        raise ValueError("total_time must be an integer multiple of step.")
    return steps


def format_repo_path(path: Path, repo_root: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def print_info_block(title: str, items) -> None:
    print()
    print(title)
    for key, value in items:
        print(f"- {key}: {value}")


def print_trajectory_progress_header() -> str:
    header = f"{'traj':>4}  {'seed':>6}  {'warmup':>8}  {'simulation':>10}  {'saved':>8}"
    separator = "-" * len(header)
    print(header)
    print(separator)
    return separator


def print_trajectory_progress_row(traj_idx: int, seed: int) -> None:
    print(f"{traj_idx:>4}  {seed:>6}  {'ok':>8}  {'ok':>10}  {'ok':>8}")


def load_initial_condition(ic_path: Path, expected_size: int) -> np.ndarray:
    if not ic_path.exists():
        raise FileNotFoundError(
            f"No saved initial condition found at '{ic_path}'. "
            "Run step_03_prepare_ic.py first."
        )

    with h5py.File(ic_path, "r") as hf:
        if "x0" not in hf:
            raise KeyError(f"The file '{ic_path}' is missing the 'x0' dataset.")
        x0 = np.asarray(hf["x0"], dtype=np.float64).reshape(-1)

    if x0.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} state components in the saved initial condition. Found {x0.size}."
        )
    return x0


# --- Full-order model ---


class KSESystem:
    """Full-order Kuramoto-Sivashinsky model with six Gaussian jets."""

    def __init__(
        self,
        tsim: float = 2000.0,
        L: float = 20.0,
        N: int = 80,
        a_dim: int = 6,
        jet_sigma: float = 0.4,
        jet_amplitude: float = 0.5,
    ):
        self.tsim = float(tsim)
        self.L = float(L)
        self.N = int(N)
        self.nu = int(a_dim)
        self.jet_sigma = float(jet_sigma)
        self.jet_amplitude = float(jet_amplitude)

        if self.N < 1:
            raise ValueError("N must be positive.")
        if self.nu < 1:
            raise ValueError("a_dim must be positive.")
        if self.nu > self.N:
            raise ValueError("a_dim cannot exceed the number of spatial grid points.")

        self.x = np.arange(self.N, dtype=np.float64) * self.L / self.N
        self.k = self.N * np.fft.fftfreq(self.N)[0 : self.N // 2 + 1] * 2.0 * np.pi / self.L
        self.ik = 1j * self.k
        self.lin = self.k**2 - self.k**4

        self.B = np.zeros((self.N, self.nu), dtype=np.float64)
        gaus = (
            1.0
            / (np.sqrt(2.0 * np.pi) * self.jet_sigma)
            * np.exp(-0.5 * ((self.x - self.x[self.N // 2]) / self.jet_sigma) ** 2)
        )
        actuator_indices = np.rint(
            (np.arange(self.nu, dtype=np.float64) + 0.5) * self.N / self.nu
        ).astype(int) % self.N
        for i, actuator_index in enumerate(actuator_indices):
            shift = int(actuator_index - self.N // 2)
            self.B[:, i] = np.roll(gaus, shift)
            self.B[:, i] = self.jet_amplitude * self.B[:, i] / np.max(self.B[:, i])

    @property
    def ns(self) -> int:
        return self.N

    def _normalize_initial_state(self, init_cond) -> np.ndarray:
        if init_cond is None:
            return np.zeros(self.N, dtype=np.float64)

        arr = np.asarray(init_cond, dtype=np.float64).reshape(-1)
        if arr.size != self.N:
            raise ValueError(f"The initial condition must have {self.N} components.")
        return arr.copy()

    def random_initial_condition(self, amplitude: float = 0.4, rng=None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        return rng.uniform(-amplitude, amplitude, self.N)

    def forcing(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.size != self.nu:
            raise ValueError(f"Each control vector must have shape ({self.nu},).")
        return np.sum(self.B * action[np.newaxis, :], axis=1)

    def nlterm(self, u_hat: np.ndarray, f_hat: np.ndarray) -> np.ndarray:
        ur = np.fft.irfft(u_hat, axis=-1)
        return -0.5 * self.ik * np.fft.rfft(ur**2, axis=-1) + f_hat

    def advance(self, state: np.ndarray, action: np.ndarray, dt: float) -> np.ndarray:
        force = self.forcing(action)
        u_hat = np.fft.rfft(np.asarray(state, dtype=np.float64), axis=-1)
        f_hat = np.fft.rfft(force, axis=-1)
        u_save = u_hat.copy()

        # Semi-implicit third-order Runge-Kutta update for the KSE.
        for stage in range(3):
            local_dt = dt / (3 - stage)
            u_hat = u_save + local_dt * self.nlterm(u_hat, f_hat)
            u_hat = (u_hat + 0.5 * self.lin * local_dt * u_save) / (1.0 - 0.5 * self.lin * local_dt)

        return np.fft.irfft(u_hat, axis=-1)

    def warmup(self, init_cond, warmup_steps: int, ts: float, action=None) -> np.ndarray:
        state = self._normalize_initial_state(init_cond)
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be nonnegative.")
        if action is None:
            action = np.zeros(self.nu, dtype=np.float64)
        for _ in range(int(warmup_steps)):
            state = self.advance(state, action, ts)
        return state

    def simulateModel(self, initCond, ctr, ts: float = 0.05):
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
        output = np.zeros((n_steps + 1, self.ns), dtype=np.float64)
        names = [f"x_{i:04d}" for i in range(1, self.ns + 1)]
        time_grid = np.linspace(0.0, self.tsim, num=n_steps + 1, endpoint=True, dtype=np.float64)
        output[0, :] = state

        for k in range(n_steps):
            state = self.advance(state, control_traj[k], ts)
            output[k + 1, :] = state

        return time_grid, output, names


# --- Diagnostic plots ---


def plot_state_trajectory(x_history: np.ndarray, time_grid: np.ndarray, x_grid: np.ndarray, out_path: Path) -> None:
    state_field = np.asarray(x_history, dtype=np.float64).T
    vmax = float(np.max(np.abs(state_field)))
    fill_levels = np.linspace(-vmax, vmax, 31)
    contour_levels = np.linspace(-vmax, vmax, 9)
    time_mesh, x_mesh = np.meshgrid(time_grid, x_grid)

    fig, ax = plt.subplots(figsize=(12, 3))
    filled = ax.contourf(
        time_mesh,
        x_mesh,
        state_field,
        levels=fill_levels,
        cmap="RdBu_r",
    )
    ax.contour(
        time_mesh,
        x_mesh,
        state_field,
        levels=contour_levels,
        colors="k",
        linewidths=1.0,
        alpha=0.75,
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("x")
    cbar_ticks = [-vmax, 0.0, vmax] if vmax > 0.0 else [0.0]
    cbar = fig.colorbar(
        filled,
        ax=ax,
        pad=0.02,
        ticks=cbar_ticks,
    )
    cbar.set_label(r"$u$", rotation=0, labelpad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_state_lines(x_history: np.ndarray, time_grid: np.ndarray, out_path: Path) -> None:
    x_history = np.asarray(x_history, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(time_grid, x_history, linewidth=0.7, alpha=0.65)
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$u_i(t)$")
    ax.set_title("States over time")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_control_trajectory(control_blocks: np.ndarray, tsim: float, out_path: Path) -> None:
    control_blocks = np.asarray(control_blocks, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(12, 3))
    vmax = float(np.max(np.abs(control_blocks)))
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
    ax.set_xlabel("Time")
    ax.set_yticks(np.arange(1, control_blocks.shape[1] + 1))
    ax.set_yticklabels([rf"$a_{i}$" for i in range(1, control_blocks.shape[1] + 1)])
    ax.set_title("Piecewise-constant control")
    cbar_ticks = [-vmax, 0.0, vmax] if vmax > 0.0 else [0.0]
    cbar = fig.colorbar(image, ax=ax, pad=0.02, ticks=cbar_ticks)
    cbar.set_label(r"$a_i$", rotation=0, labelpad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# --- Trajectory generation ---


def simulate_single_trajectory(
    fom: KSESystem,
    ts: float,
    t_final: float,
    n_control_steps: int,
    n_fine_samples: int,
    control_repeat: int,
    save_indices: np.ndarray,
    warmup_steps: int,
    random_amplitude: float,
    control_amplitude: float,
    trajectory_seed: int,
):
    rng = np.random.default_rng(trajectory_seed)

    x0_random = fom.random_initial_condition(amplitude=random_amplitude, rng=rng)
    x0 = fom.warmup(x0_random, warmup_steps=warmup_steps, ts=ts, action=np.zeros(fom.nu, dtype=np.float64))

    control_levels = rng.uniform(-control_amplitude, control_amplitude, size=(n_control_steps, fom.nu))
    control_times = np.linspace(0.0, t_final, num=n_control_steps, endpoint=False, dtype=np.float64)
    controls = {"t": control_times, "u": control_levels}

    tim_fine, output_fine, _ = fom.simulateModel(x0, controls, ts=ts)

    fine_t_grid = np.linspace(0.0, t_final, num=n_fine_samples, endpoint=True, dtype=np.float64)
    if not np.allclose(fine_t_grid, tim_fine):
        raise ValueError("The time grid returned by the simulation does not match TS.")

    control_traj = np.repeat(control_levels, control_repeat, axis=0)
    if control_traj.shape[0] != n_fine_samples - 1:
        raise ValueError("The expanded control does not match the number of simulation steps.")

    control_samples_full = np.vstack([control_traj, control_traj[-1]])

    tim = tim_fine[save_indices]
    output = output_fine[save_indices, :]
    control_samples = control_samples_full[save_indices, :]

    dataX = output.T
    dataU = np.vstack([tim.reshape(1, -1), control_samples.T])

    return {
        "control_levels": control_levels,
        "tim_fine": tim_fine,
        "output_fine": output_fine,
        "dataX": dataX,
        "dataU": dataU,
    }


def run_single_trajectory_job(
    traj_idx: int,
    ts: float,
    t_final: float,
    n_control_steps: int,
    n_fine_samples: int,
    control_repeat: int,
    save_indices: np.ndarray,
    warmup_steps: int,
    random_amplitude: float,
    control_amplitude: float,
    base_seed: int,
):
    fom = KSESystem(tsim=t_final)
    trajectory_seed = base_seed + traj_idx
    trajectory = simulate_single_trajectory(
        fom=fom,
        ts=ts,
        t_final=t_final,
        n_control_steps=n_control_steps,
        n_fine_samples=n_fine_samples,
        control_repeat=control_repeat,
        save_indices=save_indices,
        warmup_steps=warmup_steps,
        random_amplitude=random_amplitude,
        control_amplitude=control_amplitude,
        trajectory_seed=trajectory_seed,
    )
    return traj_idx, trajectory_seed, trajectory


# --- Script entry point ---


if __name__ == "__main__":
    # Experiment settings
    TS = 0.25                           # KSE solver time step.
    DT = 1.0                            # Duration of each control block.
    DT_SAVE = 0.25                      # Time between saved snapshots.
    T_FINAL = 100                       # Duration of each trajectory.
    N_TRAJECTORIES = 1000               # Number of independent trajectories.
    WARMUP_STEPS = 200000               # Unforced steps to approach the attractor.
    RANDOM_AMPLITUDE = 1                # Half-width of the initial-state sampling range before warmup.
    CONTROL_AMPLITUDE = 1               # Controls are sampled uniformly from [-CONTROL_AMPLITUDE, CONTROL_AMPLITUDE].
    BASE_SEED = 1                       # Trajectory i uses BASE_SEED + i.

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
    SAVE_INDICES = np.arange(0, N_FINE_SAMPLES, SAVE_REPEAT, dtype=int)

    if SAVE_INDICES.shape[0] != N_SAVED_SAMPLES:
        raise ValueError("The snapshot time grid does not match DT_SAVE.")
    if SAVE_INDICES[-1] != N_FINE_SAMPLES - 1:
        raise ValueError("The simulation horizon must be an integer multiple of DT_SAVE.")

    # Parallel simulation and HDF5 output
    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / "data_FOM.h5"

    fom = KSESystem(tsim=T_FINAL)

    ns = fom.ns
    nu = fom.nu

    first_plot_data = None

    progress_separator = print_trajectory_progress_header()
    with h5py.File(data_path, "w") as hf:
        hf.attrs["ts"] = DT_SAVE
        hf.attrs["ns"] = ns
        hf.attrs["nu"] = nu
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
                    WARMUP_STEPS,
                    RANDOM_AMPLITUDE,
                    CONTROL_AMPLITUDE,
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
    states_lines_path = fig_dir / "states_lines.png"
    control_path = fig_dir / "control.png"

    plot_state_trajectory(first_plot_data["output_fine"], first_plot_data["tim_fine"], fom.x, states_path)
    plot_state_lines(first_plot_data["output_fine"], first_plot_data["tim_fine"], states_lines_path)
    plot_control_trajectory(first_plot_data["control_levels"], T_FINAL, control_path)
