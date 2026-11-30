from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import casadi as ca
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyomo.dae as pydae
import pyomo.environ as pyomo
from pyomo.dae.simulator import convert_pyomo2casadi

REPO_ROOT = Path(__file__).resolve().parents[1]

# Limit threads per worker to avoid oversubscription.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


# --- Time grid and progress reporting ---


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


def print_trajectory_progress_header() -> str:
    header = f"{'traj':>4}  {'seed':>6}  {'simulation':>10}  {'saved':>8}"
    separator = "-" * len(header)
    print(header)
    print(separator)
    return separator


def print_trajectory_progress_row(traj_idx: int, seed: int) -> None:
    print(f"{traj_idx:>4}  {seed:>6}  {'ok':>10}  {'ok':>8}")


# --- Full-order model ---


class _ReactorSimulator(pydae.Simulator):
    """Integrate the Pyomo model with piecewise-constant inputs."""

    def _simulate_with_casadi_with_inputs(
        self, initcon, tsim, varying_inputs, integrator, integrator_options
    ):
        # Integrate each interval over [0, 1] with its actual duration as a scale factor.
        duration = ca.SX.sym("duration")
        states = ca.vertcat(*(self._templatemap[var] for var in self._diffvars))
        inputs = [self._templatemap[var] for var in self._siminputvars.values()]
        derivatives = [convert_pyomo2casadi(self._rhsdict[var]) for var in self._derivlist]
        dae = {
            "x": states,
            "p": ca.vertcat(duration, *inputs),
            "ode": duration * ca.vertcat(*derivatives),
        }
        if self._simalgvars:
            dae["z"] = ca.vertcat(*(self._templatemap[var] for var in self._simalgvars))
            dae["alg"] = ca.vertcat(*(convert_pyomo2casadi(eq) for eq in self._alglist))

        step = ca.integrator("F", integrator, dae, 0.0, 1.0, integrator_options)
        parameters = [np.diff(tsim, prepend=tsim[0])]
        for control in self._siminputvars:
            profile = varying_inputs[control]
            switch_times = sorted(profile)
            levels = np.asarray([profile[time] for time in switch_times], dtype=np.float64)
            # Use the control value at the start of each interval.
            indices = np.searchsorted(switch_times, tsim[:-1], side="right") - 1
            parameters.append(np.concatenate(([profile[0]], levels[indices])))

        solution = step.mapaccum("simulator", len(tsim))(x0=initcon, p=np.vstack(parameters))
        states = solution["xf"].full().T
        if self._simalgvars:
            states = np.column_stack((states, solution["zf"].full().T))
        return tsim, states


class Reactor:
    def __init__(self, tsim=100.0):
        self.model = self.createModel(tf=tsim)
        self.inputs = pyomo.Suffix(direction=pyomo.Suffix.LOCAL)

    def setInputs(self, u):
        m = self.model
        for key in u:
            if key == "Q":
                self.inputs[m.Q] = {i_: j_ for i_, j_ in zip(u["t"], u[key])}
            if key == "F":
                self.inputs[m.F] = {i_: j_ for i_, j_ in zip(u["t"], u[key])}
            if key == "CA0":
                self.inputs[m.CA0] = {i_: j_ for i_, j_ in zip(u["t"], u[key])}
            if key == "Tr0":
                self.inputs[m.Tr0] = {i_: j_ for i_, j_ in zip(u["t"], u[key])}

    def simulateModel(self, initCond, ctr, ts=1.0):
        self.setInputs(ctr)
        opts = {"reltol": 1e-6, "abstol": 1e-6}
        sim = _ReactorSimulator(self.model, package="casadi")

        tt, xx = sim.simulate(
            tstep=ts,
            integrator="idas",
            initcon=initCond,
            varying_inputs=self.inputs,
            integrator_options=opts,
        )

        nn = list(map(str, sim.get_variable_order(vartype=None) + sim.get_variable_order(vartype="algebraic")))
        return tt, xx, nn

    def createModel(self, tf):
        model = pyomo.ConcreteModel()

        # Continuous time domain in hours
        t = model.t = pydae.ContinuousSet(bounds=(0.0, tf))

        # Control
        model.CA0 = pyomo.Var(t, initialize=1, bounds=(0.5, 7.5))
        model.Tr0 = pyomo.Var(t, initialize=1, bounds=(0, 1))
        model.Q = pyomo.Var(t, initialize=1, bounds=(-5e5, 5e5))
        model.F = pyomo.Var(t, initialize=1, bounds=(-5e5, 5e5))

        # Variables
        model.CA = pyomo.Var(t, initialize=1, bounds=(0, 2))
        model.Tr = pyomo.Var(t, initialize=300, bounds=(300, 600))

        # Time derivatives
        model.dCAdt = pydae.DerivativeVar(model.CA)
        model.dTrdt = pydae.DerivativeVar(model.Tr)

        # Dynamics
        model.f1 = pyomo.Constraint(
            t,
            rule=lambda m, k: model.dCAdt[k]
            == m.F[k] / 1.0 * (model.CA0[k] - model.CA[k])
            - 8.46e6 * pyomo.exp(-5e4 / (8.314 * m.Tr[k])) * m.CA[k] ** 2,
        )

        model.f2 = pyomo.Constraint(
            t,
            rule=lambda m, k: model.dTrdt[k]
            == m.F[k] / 1.0 * (model.Tr0[k] - model.Tr[k])
            - -1.15e4
            / (1000 * 0.231)
            * 8.46e6
            * pyomo.exp(-5e4 / (8.314 * m.Tr[k]))
            * m.CA[k] ** 2
            + m.Q[k] / (1000 * 0.231 * 1.0),
        )

        return model


# --- Initial conditions and warmup ---


def sample_initial_condition(
    rng,
    center: np.ndarray,
    amplitude: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    center = np.asarray(center, dtype=np.float64)
    amplitude = np.asarray(amplitude, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    x0 = center + rng.uniform(-amplitude, amplitude, size=center.shape)
    return np.clip(x0, lower, upper)


def simulate_warmup(
    x0: np.ndarray,
    ts: float,
    warmup_time: float,
    warmup_q: float,
    ca0_value: float,
    f_value: float,
    tr0_value: float,
) -> np.ndarray:
    """Simulate a short warmup at nominal control and return the final state."""
    if warmup_time <= 0.0:
        return np.asarray(x0, dtype=np.float64)

    control_times = np.asarray([0.0, warmup_time], dtype=np.float64)
    controls = {
        "t": control_times,
        "Q": np.full(control_times.shape[0], warmup_q, dtype=np.float64),
        "CA0": np.full(control_times.shape[0], ca0_value, dtype=np.float64),
        "F": np.full(control_times.shape[0], f_value, dtype=np.float64),
        "Tr0": np.full(control_times.shape[0], tr0_value, dtype=np.float64),
    }

    fom = Reactor(tsim=warmup_time)
    _, output_raw, _ = fom.simulateModel(np.asarray(x0, dtype=np.float64).tolist(), controls, ts=ts)
    return np.asarray(output_raw[-1, :2], dtype=np.float64)


# --- Diagnostic plots ---


def plot_state_trajectory(x_history: np.ndarray, time_grid: np.ndarray, out_path: Path) -> None:
    x_history = np.asarray(x_history, dtype=np.float64)
    state_labels = ("CA", "Tr")

    fig, axs = plt.subplots(x_history.shape[1], 1, figsize=(12, 6), sharex=True)
    if x_history.shape[1] == 1:
        axs = [axs]

    for i, ax in enumerate(axs):
        label = state_labels[i] if i < len(state_labels) else f"x_{i + 1}"
        ax.plot(time_grid, x_history[:, i], linewidth=1.2, label=label)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        ax.legend()

    axs[-1].set_xlabel("Time")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_control_trajectory(control_blocks: np.ndarray, tsim: float, out_path: Path) -> None:
    control_blocks = np.asarray(control_blocks, dtype=np.float64).reshape(-1)
    control_times = np.linspace(0.0, tsim, num=control_blocks.shape[0], endpoint=False, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.step(control_times, control_blocks, where="post", linewidth=1.4, label="Q")
    ax.set_xlabel("Time")
    ax.set_ylabel("Q")
    ax.set_title("Piecewise-constant control")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# --- Trajectory generation ---


def simulate_single_trajectory(
    ts: float,
    t_final: float,
    n_control_steps: int,
    n_fine_samples: int,
    control_repeat: int,
    save_indices: np.ndarray,
    initial_center: np.ndarray,
    initial_amplitude: np.ndarray,
    initial_lower: np.ndarray,
    initial_upper: np.ndarray,
    q_min: float,
    q_max: float,
    warmup_time: float,
    warmup_q: float,
    ca0_value: float,
    f_value: float,
    tr0_value: float,
    trajectory_seed: int,
):
    rng = np.random.default_rng(trajectory_seed)
    x0_sampled = sample_initial_condition(
        rng=rng,
        center=initial_center,
        amplitude=initial_amplitude,
        lower=initial_lower,
        upper=initial_upper,
    )
    x0 = simulate_warmup(
        x0=x0_sampled,
        ts=ts,
        warmup_time=warmup_time,
        warmup_q=warmup_q,
        ca0_value=ca0_value,
        f_value=f_value,
        tr0_value=tr0_value,
    )

    control_levels = rng.uniform(q_min, q_max, size=n_control_steps).astype(np.float64)
    control_times = np.linspace(0.0, t_final, num=n_control_steps, endpoint=False, dtype=np.float64)
    controls = {
        "t": control_times,
        "Q": control_levels,
        "CA0": np.full(n_control_steps, ca0_value, dtype=np.float64),
        "F": np.full(n_control_steps, f_value, dtype=np.float64),
        "Tr0": np.full(n_control_steps, tr0_value, dtype=np.float64),
    }

    fom = Reactor(tsim=t_final)
    tim_raw, output_raw, _ = fom.simulateModel(x0.tolist(), controls, ts=ts)

    fine_t_grid = np.linspace(0.0, t_final, num=n_fine_samples, endpoint=True, dtype=np.float64)
    output_fine = np.vstack(
        [
            np.interp(fine_t_grid, tim_raw, output_raw[:, i])
            for i in range(2)
        ]
    ).T

    control_traj = np.repeat(control_levels, control_repeat, axis=0)
    if control_traj.shape[0] != n_fine_samples - 1:
        raise ValueError("The expanded control does not match the number of simulation steps.")

    control_samples_full = np.concatenate([control_traj, control_traj[-1:]])

    tim = fine_t_grid[save_indices]
    output = output_fine[save_indices, :]
    control_samples = control_samples_full[save_indices]

    dataX = output.T
    dataU = np.vstack([tim.reshape(1, -1), control_samples.reshape(1, -1)])

    return {
        "control_levels": control_levels,
        "tim_fine": fine_t_grid,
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
    initial_center: np.ndarray,
    initial_amplitude: np.ndarray,
    initial_lower: np.ndarray,
    initial_upper: np.ndarray,
    q_min: float,
    q_max: float,
    warmup_time: float,
    warmup_q: float,
    ca0_value: float,
    f_value: float,
    tr0_value: float,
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
        initial_center=initial_center,
        initial_amplitude=initial_amplitude,
        initial_lower=initial_lower,
        initial_upper=initial_upper,
        q_min=q_min,
        q_max=q_max,
        warmup_time=warmup_time,
        warmup_q=warmup_q,
        ca0_value=ca0_value,
        f_value=f_value,
        tr0_value=tr0_value,
        trajectory_seed=trajectory_seed,
    )
    return traj_idx, trajectory_seed, trajectory


# --- Script entry point ---


if __name__ == "__main__":
    # Experiment settings
    TS = 1 / 60                         # Reactor solver time step [h].
    DT = 1                              # Duration of each control block [h].
    DT_SAVE = 1 / 60                    # Time between saved snapshots [h].
    T_FINAL = 60                        # Duration of each trajectory [h].
    N_TRAJECTORIES = 500                # Number of independent trajectories.

    WARMUP_TIME = 15 / 60               # Warmup duration excluded from the dataset [h].
    WARMUP_Q = 0                        # Fixed Q during warmup.

    X0_CENTER = np.array([1.10, 445.2])  # Center for sampling initial states [CA, Tr].
    X0_AMPLITUDE = np.array([0.2, 20])  # Uniform sampling half-width around X0_CENTER.
    X0_LOWER = np.array([0.9, 425.0])   # Lower bounds for the initial state.
    X0_UPPER = np.array([1.3, 465.0])   # Upper bounds for the initial state.

    Q_MIN = -2000.0                     # Lower bound on Q.
    Q_MAX = 10000.0                     # Upper bound on Q.

    CA0_VALUE = 4.0                     # Constant feed concentration.
    F_VALUE = 5.0                       # Constant flow rate.
    TR0_VALUE = 300.0                   # Constant feed temperature.

    BASE_SEED = 0                       # Trajectory i uses BASE_SEED + i.

    # Configuration validation and time grids

    if N_TRAJECTORIES < 1:
        raise ValueError("N_TRAJECTORIES must be at least 1.")

    # Leave one logical CPU free when possible. Windows supports up to 61 workers.
    MAX_WORKERS = max(1, min(61, N_TRAJECTORIES, (os.cpu_count() or 1) - 1))

    if Q_MIN > Q_MAX:
        raise ValueError("Q_MIN must be less than or equal to Q_MAX.")
    if WARMUP_TIME < 0.0:
        raise ValueError("WARMUP_TIME must be nonnegative.")
    if WARMUP_TIME > 0.0:
        compute_num_steps(WARMUP_TIME, TS)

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
    if N_CONTROL_STEPS * CONTROL_REPEAT != N_FINE_SAMPLES - 1:
        raise ValueError("The control time grid does not match TS.")

    # Parallel simulation and HDF5 output
    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / "data_FOM.h5"

    ns = 2
    nu = 1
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
                    X0_CENTER,
                    X0_AMPLITUDE,
                    X0_LOWER,
                    X0_UPPER,
                    Q_MIN,
                    Q_MAX,
                    WARMUP_TIME,
                    WARMUP_Q,
                    CA0_VALUE,
                    F_VALUE,
                    TR0_VALUE,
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

    plot_state_trajectory(first_plot_data["output_fine"], first_plot_data["tim_fine"], states_path)
    plot_control_trajectory(first_plot_data["control_levels"], T_FINAL, control_path)
