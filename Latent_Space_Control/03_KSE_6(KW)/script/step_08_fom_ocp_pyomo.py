"""Solve the full-order KSE optimal control problem with Pyomo and IPOPT."""

from __future__ import annotations

# --- Imports and project paths ---
from pathlib import Path
import resource
import sys
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from script.step_01_generate_data import KSESystem, load_initial_condition, plot_control_trajectory
from src.utils import compute_num_steps


# --- OCP settings and costs ---
# Use the same sampling interval and total duration as the ROM experiment.
DT = 0.25
T_FINAL = 30
N_STEPS = compute_num_steps(T_FINAL, DT)

# Stabilize the KSE field toward its laminar state u(x) = 0.
REFERENCE_TYPE = "zero"

# Set the actuator bounds and the initial guess used over the horizon.
# Supply the last applied input in U_PREV to penalize the first control jump.
U_MIN = -1
U_MAX = 1
U_INIT = 0.0
U_PREV = None

# Weight tracking over time, terminal tracking, control effort, and input changes.
# DT / T_FINAL averages the stage tracking error over the horizon.
W_TRACK = DT / T_FINAL
W_TERM = 1
W_U = 1e-3
W_DU = 1e-1/6

# --- Solver settings ---
SOLVER_NAME = "ipopt"
SOLVER_OPTIONS = {
    "max_iter": 500,
    "tol": 1e-6,
    "print_level": 5,
    "hessian_approximation": "limited-memory",
}


# --- Initial and reference states ---
def coerce_control_vector(value, dim: int, name: str) -> np.ndarray:
    """Broadcast a scalar or validate one entry per actuator."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((dim,), float(arr), dtype=np.float64)

    arr = arr.reshape(-1)
    if arr.size != dim:
        raise ValueError(f"{name} must have {dim} entries. Got {arr.size}.")
    return arr


def load_initial_state(fom: KSESystem) -> np.ndarray:
    """Load the same initial condition used by the ROM OCP."""
    return load_initial_condition(
        REPO_ROOT / "data" / "ic_FOM.h5",
        expected_size=fom.ns,
    )


def build_reference_state(fom: KSESystem) -> np.ndarray:
    """Return the zero reference on the physical grid."""
    if REFERENCE_TYPE != "zero":
        raise ValueError(f"Unsupported reference type: {REFERENCE_TYPE}")
    return np.zeros(fom.ns, dtype=np.float64)


# --- Semi-implicit Runge-Kutta integration ---
def spectral_real_matrix(multiplier: np.ndarray, n_state: int) -> np.ndarray:
    """Represent a Fourier multiplier as a real matrix on the physical grid."""
    multiplier = np.asarray(multiplier, dtype=np.complex128).reshape(-1)
    expected_size = n_state // 2 + 1
    if multiplier.size != expected_size:
        raise ValueError(
            f"The Fourier multiplier must have {expected_size} entries. Got {multiplier.size}."
        )

    basis_hat = np.fft.rfft(np.eye(n_state, dtype=np.float64), axis=0)
    mapped_basis = np.fft.irfft(multiplier[:, np.newaxis] * basis_hat, n=n_state, axis=0)
    return np.asarray(mapped_basis, dtype=np.float64)


def build_stage_operators(fom: KSESystem, dt: float) -> tuple[dict[str, np.ndarray], ...]:
    """Build the physical-space operators for the three KSE integration stages."""
    # The matrices depend on the spatial discretization and time step only.
    operators: list[dict[str, np.ndarray]] = []
    for stage in range(3):
        local_dt = float(dt) / (3 - stage)
        denominator = 1.0 - 0.5 * fom.lin * local_dt

        state_multiplier = (1.0 + 0.5 * fom.lin * local_dt) / denominator
        nonlinear_multiplier = local_dt * (-0.5 * fom.ik) / denominator
        forcing_multiplier = local_dt / denominator

        state_matrix = spectral_real_matrix(state_multiplier, fom.ns)
        nonlinear_matrix = spectral_real_matrix(nonlinear_multiplier, fom.ns)
        forcing_matrix = spectral_real_matrix(forcing_multiplier, fom.ns) @ fom.B
        operators.append(
            {
                "state": state_matrix,
                "nonlinear": nonlinear_matrix,
                "control": forcing_matrix,
            }
        )

    return tuple(operators)


def advance_with_operators(
    state: np.ndarray,
    action: np.ndarray,
    operators: tuple[dict[str, np.ndarray], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate one time step and return both intermediate stages and the next state."""
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    action = np.asarray(action, dtype=np.float64).reshape(-1)

    stages: list[np.ndarray] = []
    previous_stage = state
    for operator in operators:
        current_stage = (
            operator["state"] @ state
            + operator["nonlinear"] @ np.square(previous_stage)
            + operator["control"] @ action
        )
        stages.append(np.asarray(current_stage, dtype=np.float64))
        previous_stage = current_stage

    return stages[0], stages[1], stages[2]


def verify_stage_operators(
    fom: KSESystem,
    operators: tuple[dict[str, np.ndarray], ...],
    dt: float,
) -> float:
    """Check the physical-space formulation against KSESystem.advance()."""
    rng = np.random.default_rng(42)
    max_abs_error = 0.0
    for _ in range(4):
        state = rng.uniform(-1.0, 1.0, size=fom.ns)
        action = rng.uniform(U_MIN, U_MAX, size=fom.nu)
        expected = fom.advance(state, action, dt)
        _, _, obtained = advance_with_operators(state, action, operators)
        max_abs_error = max(max_abs_error, float(np.max(np.abs(expected - obtained))))

    if not np.isfinite(max_abs_error) or max_abs_error > 1e-10:
        raise RuntimeError(
            "The physical-space operators do not reproduce KSESystem.advance(). "
            f"Maximum absolute error: {max_abs_error:.3e}."
        )
    return max_abs_error


# --- Pyomo model ---
def build_initial_guess(
    x0: np.ndarray,
    u_init: np.ndarray,
    operators: tuple[dict[str, np.ndarray], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate the initial control guess to initialize the state and stage variables."""
    x_guess = np.empty((N_STEPS + 1, x0.size), dtype=np.float64)
    stage_1_guess = np.empty((N_STEPS, x0.size), dtype=np.float64)
    stage_2_guess = np.empty((N_STEPS, x0.size), dtype=np.float64)
    u_guess = np.tile(u_init.reshape(1, -1), (N_STEPS, 1))
    x_guess[0] = x0

    for k in range(N_STEPS):
        stage_1, stage_2, next_state = advance_with_operators(x_guess[k], u_guess[k], operators)
        stage_1_guess[k] = stage_1
        stage_2_guess[k] = stage_2
        x_guess[k + 1] = next_state

    return x_guess, stage_1_guess, stage_2_guess, u_guess


def build_row_terms(matrix: np.ndarray, tolerance: float = 1e-14):
    """Collect coefficients above the tolerance for each row of a constant matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    row_terms: dict[int, tuple[tuple[int, float], ...]] = {}
    for row_idx, row in enumerate(matrix):
        indices = np.flatnonzero(np.abs(row) > tolerance)
        row_terms[row_idx] = tuple((int(col), float(row[col])) for col in indices)
    return row_terms


def build_pyomo_model(
    fom: KSESystem,
    operators: tuple[dict[str, np.ndarray], ...],
    x0: np.ndarray,
    x_ref: np.ndarray,
) -> pyo.ConcreteModel:
    """Formulate the full-order OCP with the three semi-implicit integration stages."""
    u_init = coerce_control_vector(U_INIT, fom.nu, "U_INIT")
    x_guess, stage_1_guess, stage_2_guess, u_guess = build_initial_guess(x0, u_init, operators)

    operator_terms = []
    for operator in operators:
        operator_terms.append(
            {
                "state": build_row_terms(operator["state"]),
                "nonlinear": build_row_terms(operator["nonlinear"]),
                "control": build_row_terms(operator["control"]),
            }
        )

    # Define the state at each time point and the stages and controls for each interval.
    model = pyo.ConcreteModel(name="kse_fom_ocp_pyomo")
    model.T = pyo.RangeSet(0, N_STEPS)
    model.K = pyo.RangeSet(0, N_STEPS - 1)
    model.P = pyo.RangeSet(0, fom.ns - 1)
    model.U = pyo.RangeSet(0, fom.nu - 1)

    model.x = pyo.Var(
        model.T,
        model.P,
        initialize=lambda _m, k, p: float(x_guess[int(k), int(p)]),
    )
    model.stage_1 = pyo.Var(
        model.K,
        model.P,
        initialize=lambda _m, k, p: float(stage_1_guess[int(k), int(p)]),
    )
    model.stage_2 = pyo.Var(
        model.K,
        model.P,
        initialize=lambda _m, k, p: float(stage_2_guess[int(k), int(p)]),
    )
    model.u = pyo.Var(
        model.K,
        model.U,
        bounds=(U_MIN, U_MAX),
        initialize=lambda _m, k, j: float(u_guess[int(k), int(j)]),
    )

    for state_idx in range(fom.ns):
        model.x[0, state_idx].fix(float(x0[state_idx]))

    # Each stage uses the start-of-step state and evaluates the nonlinear term
    # at the preceding stage. The final stage gives the state at the next time point.
    def stage_expression(m, k, p, terms, previous_stage):
        state_part = pyo.quicksum(
            coeff * m.x[k, state_idx]
            for state_idx, coeff in terms["state"][int(p)]
        )
        nonlinear_part = pyo.quicksum(
            coeff * previous_stage(m, k, state_idx) ** 2
            for state_idx, coeff in terms["nonlinear"][int(p)]
        )
        control_part = pyo.quicksum(
            coeff * m.u[k, control_idx]
            for control_idx, coeff in terms["control"][int(p)]
        )
        return state_part + nonlinear_part + control_part

    def stage_1_rule(m, k, p):
        rhs = stage_expression(m, k, p, operator_terms[0], lambda mm, kk, q: mm.x[kk, q])
        return m.stage_1[k, p] == rhs

    def stage_2_rule(m, k, p):
        rhs = stage_expression(m, k, p, operator_terms[1], lambda mm, kk, q: mm.stage_1[kk, q])
        return m.stage_2[k, p] == rhs

    def dynamics_rule(m, k, p):
        rhs = stage_expression(m, k, p, operator_terms[2], lambda mm, kk, q: mm.stage_2[kk, q])
        return m.x[k + 1, p] == rhs

    model.rk_stage_1 = pyo.Constraint(model.K, model.P, rule=stage_1_rule)
    model.rk_stage_2 = pyo.Constraint(model.K, model.P, rule=stage_2_rule)
    model.dynamics = pyo.Constraint(model.K, model.P, rule=dynamics_rule)

    # Average tracking terms across grid points and control effort across actuators.
    state_scale = 1.0 / fom.ns
    control_scale = 1.0 / fom.nu

    stage_cost = pyo.quicksum(
        (model.x[k + 1, p] - float(x_ref[p])) ** 2
        for k in range(N_STEPS)
        for p in range(fom.ns)
    )
    terminal_cost = pyo.quicksum(
        (model.x[N_STEPS, p] - float(x_ref[p])) ** 2
        for p in range(fom.ns)
    )
    control_cost = pyo.quicksum(
        model.u[k, j] ** 2
        for k in range(N_STEPS)
        for j in range(fom.nu)
    )

    delta_u_cost = pyo.quicksum(
        (model.u[k, j] - model.u[k - 1, j]) ** 2
        for k in range(1, N_STEPS)
        for j in range(fom.nu)
    )
    if U_PREV is not None:
        u_prev = coerce_control_vector(U_PREV, fom.nu, "U_PREV")
        initial_jump_cost = pyo.quicksum(
            (model.u[0, j] - float(u_prev[j])) ** 2
            for j in range(fom.nu)
        )
        delta_u_cost = initial_jump_cost + delta_u_cost

    model.objective = pyo.Objective(
        expr=(
            W_TRACK * state_scale * stage_cost
            + W_TERM * state_scale * terminal_cost
            + W_U * control_scale * control_cost
            + W_DU * delta_u_cost
        ),
        sense=pyo.minimize,
    )
    return model


# --- Solve and replay the optimized controls ---
def solve_model(model: pyo.ConcreteModel):
    """Solve the OCP and measure elapsed time and solver CPU time."""
    solver = pyo.SolverFactory(SOLVER_NAME)
    if solver is None:
        raise RuntimeError(f"Could not create the Pyomo solver '{SOLVER_NAME}'.")

    if SOLVER_NAME == "ipopt":
        ipopt_executable = Path(sys.executable).parent / "ipopt"
        if not ipopt_executable.exists():
            raise RuntimeError(
                f"IPOPT executable not found at {ipopt_executable}. "
                "Install IPOPT in the active Python environment."
            )
        solver.set_executable(str(ipopt_executable), validate=True)

    cpu_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall_start = perf_counter()
    results = solver.solve(model, tee=True, options=SOLVER_OPTIONS)
    total_seconds_ipopt = perf_counter() - wall_start
    cpu_end = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_seconds_ipopt = (
        cpu_end.ru_utime
        + cpu_end.ru_stime
        - cpu_start.ru_utime
        - cpu_start.ru_stime
    )
    return results, total_seconds_ipopt, cpu_seconds_ipopt


def extract_solution(model: pyo.ConcreteModel, fom: KSESystem) -> tuple[np.ndarray, np.ndarray]:
    """Extract the states and controls from the solved Pyomo model."""
    u_opt = np.asarray(
        [[pyo.value(model.u[k, j]) for j in range(fom.nu)] for k in range(N_STEPS)],
        dtype=np.float64,
    )
    x_pyomo = np.asarray(
        [[pyo.value(model.x[k, p]) for p in range(fom.ns)] for k in range(N_STEPS + 1)],
        dtype=np.float64,
    )
    return u_opt, x_pyomo


def simulate_fom(
    fom: KSESystem,
    x0: np.ndarray,
    u_opt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay the optimized controls on the original full-order model."""
    controls = {
        "t": np.arange(N_STEPS, dtype=np.float64) * DT,
        "u": np.asarray(u_opt, dtype=np.float64),
    }
    time_grid, x_fom, _ = fom.simulateModel(x0, controls, ts=DT)
    return np.asarray(time_grid, dtype=np.float64), np.asarray(x_fom, dtype=np.float64)


# --- Solution diagnostics ---
def compute_objective_components(
    x_traj: np.ndarray,
    u_traj: np.ndarray,
    x_ref: np.ndarray,
    n_u: int,
) -> dict[str, float]:
    """Recompute each weighted cost term from the optimized trajectories."""
    track = W_TRACK * float(np.sum(np.mean((x_traj[1:] - x_ref) ** 2, axis=1)))
    terminal = W_TERM * float(np.mean((x_traj[-1] - x_ref) ** 2))
    control = W_U * float(np.sum(np.sum(u_traj**2, axis=1) / n_u))

    differences = np.diff(u_traj, axis=0)
    if U_PREV is not None:
        u_prev = coerce_control_vector(U_PREV, n_u, "U_PREV")
        differences = np.vstack([u_traj[0] - u_prev, differences])
    delta_control = W_DU * float(np.sum(differences**2))

    return {
        "track": track,
        "terminal": terminal,
        "control": control,
        "delta_control": delta_control,
        "total": track + terminal + control + delta_control,
    }


# --- Validation figures ---
def plot_state_comparison(
    time_grid: np.ndarray,
    space_grid: np.ndarray,
    x_pyomo: np.ndarray,
    x_fom: np.ndarray,
    out_path: Path,
) -> None:
    """Compare the Pyomo state trajectory with the independent FOM replay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vmax = float(max(np.max(np.abs(x_pyomo)), np.max(np.abs(x_fom)), 1e-12))
    levels = np.linspace(-vmax, vmax, 31)
    time_mesh, space_mesh = np.meshgrid(time_grid, space_grid)

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, sharey=True)
    for ax, title, trajectory in zip(
        axes,
        ("Pyomo trajectory", "FOM simulation"),
        (x_pyomo, x_fom),
    ):
        image = ax.contourf(time_mesh, space_mesh, trajectory.T, levels=levels, cmap="RdBu_r")
        ax.set_ylabel("x")
        ax.set_title(title)

    axes[-1].set_xlabel("Time")
    fig.colorbar(image, ax=axes, pad=0.02)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_tracking_rmse(
    time_grid: np.ndarray,
    x_pyomo: np.ndarray,
    x_fom: np.ndarray,
    x_ref: np.ndarray,
    out_path: Path,
) -> None:
    """Plot the tracking RMSE of the Pyomo trajectory and FOM replay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rmse_pyomo = np.sqrt(np.mean((x_pyomo - x_ref) ** 2, axis=1))
    rmse_fom = np.sqrt(np.mean((x_fom - x_ref) ** 2, axis=1))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(time_grid, rmse_pyomo, label="Pyomo", linewidth=2.0)
    ax.plot(time_grid, rmse_fom, label="FOM", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Time")
    ax.set_ylabel("RMSE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_final_state_profile(
    x0: np.ndarray,
    x_pyomo_final: np.ndarray,
    x_fom_final: np.ndarray,
    x_ref: np.ndarray,
    space_grid: np.ndarray,
    actuator_positions: np.ndarray,
    out_path: Path,
) -> None:
    """Compare the initial state, final states, and reference on the spatial grid."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    x_pyomo_final = np.asarray(x_pyomo_final, dtype=np.float64).reshape(-1)
    x_fom_final = np.asarray(x_fom_final, dtype=np.float64).reshape(-1)
    x_ref = np.asarray(x_ref, dtype=np.float64).reshape(-1)
    rmse_pyomo = float(np.sqrt(np.mean(np.square(x_pyomo_final - x_ref))))
    rmse_fom = float(np.sqrt(np.mean(np.square(x_fom_final - x_ref))))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(space_grid, x0, linewidth=1.4, alpha=0.75, label="Initial state")
    ax.plot(space_grid, x_pyomo_final, linewidth=2.0, label="Final Pyomo state")
    ax.plot(space_grid, x_fom_final, linewidth=2.0, linestyle="--", label="Final FOM state")
    ax.plot(space_grid, x_ref, color="k", linewidth=1.2, linestyle=":", label="Reference")

    y_min, y_max = ax.get_ylim()
    y_span = y_max - y_min
    label_y = y_max - 0.04 * y_span if y_span > 0.0 else y_max
    for actuator_idx, actuator_x in enumerate(np.asarray(actuator_positions, dtype=np.float64), start=1):
        ax.axvline(actuator_x, color="0.35", linestyle=":", linewidth=1.0, alpha=0.65)
        ax.text(
            actuator_x,
            label_y,
            f"a{actuator_idx}",
            ha="center",
            va="top",
            fontsize=9,
            color="0.25",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 1.5},
        )
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel("x")
    ax.set_ylabel("u(x)")
    ax.set_title(
        "Final FOM OCP state | "
        f"RMSE Pyomo={rmse_pyomo:.2e}, FOM={rmse_fom:.2e}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# --- Solution export ---
def save_results(
    time_grid: np.ndarray,
    fom: KSESystem,
    x0: np.ndarray,
    x_ref: np.ndarray,
    u_opt: np.ndarray,
    x_pyomo: np.ndarray,
    x_fom: np.ndarray,
    results,
    objective_value: float,
    objective_components: dict[str, float],
    total_seconds_ipopt: float,
    cpu_seconds_ipopt: float,
    stage_operator_error: float,
) -> None:
    """Save the trajectories, experiment settings, and solver diagnostics."""
    out_dir = REPO_ROOT / "ocp_solutions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fom_ocp_pyomo_result.npz"

    solver_status = getattr(results.solver, "status", "unknown")
    termination = getattr(results.solver, "termination_condition", "unknown")
    termination_text = str(termination)
    solver_status_text = str(solver_status)
    status_code = 0 if termination_text.lower() == "optimal" else 1
    status_msg = f"solver={solver_status_text}; termination={termination_text}"

    terminal_rmse_pyomo = float(np.sqrt(np.mean((x_pyomo[-1] - x_ref) ** 2)))
    terminal_rmse_fom = float(np.sqrt(np.mean((x_fom[-1] - x_ref) ** 2)))
    replay_max_abs_error = float(np.max(np.abs(x_pyomo - x_fom)))

    np.savez(
        out_path,
        time=np.asarray(time_grid, dtype=np.float64),
        x0=np.asarray(x0, dtype=np.float64),
        x_ref=np.asarray(x_ref, dtype=np.float64),
        u_opt_phys=np.asarray(u_opt, dtype=np.float64),
        x_fom_pyomo=np.asarray(x_pyomo, dtype=np.float64),
        x_fom_simulated=np.asarray(x_fom, dtype=np.float64),
        reference_type=np.asarray(REFERENCE_TYPE),
        n_x=np.asarray(fom.ns, dtype=np.int64),
        n_u=np.asarray(fom.nu, dtype=np.int64),
        dt=np.asarray(DT, dtype=np.float64),
        t_final=np.asarray(T_FINAL, dtype=np.float64),
        u_min=np.asarray(U_MIN, dtype=np.float64),
        u_max=np.asarray(U_MAX, dtype=np.float64),
        u_init=np.asarray(U_INIT, dtype=np.float64),
        u_prev=np.asarray([] if U_PREV is None else U_PREV, dtype=np.float64),
        w_track=np.asarray(W_TRACK, dtype=np.float64),
        w_term=np.asarray(W_TERM, dtype=np.float64),
        w_u=np.asarray(W_U, dtype=np.float64),
        w_du=np.asarray(W_DU, dtype=np.float64),
        objective=np.asarray(objective_value, dtype=np.float64),
        objective_track=np.asarray(objective_components["track"], dtype=np.float64),
        objective_terminal=np.asarray(objective_components["terminal"], dtype=np.float64),
        objective_control=np.asarray(objective_components["control"], dtype=np.float64),
        objective_delta_control=np.asarray(objective_components["delta_control"], dtype=np.float64),
        objective_recomputed=np.asarray(objective_components["total"], dtype=np.float64),
        terminal_rmse=np.asarray(terminal_rmse_fom, dtype=np.float64),
        terminal_rmse_pyomo=np.asarray(terminal_rmse_pyomo, dtype=np.float64),
        replay_max_abs_error=np.asarray(replay_max_abs_error, dtype=np.float64),
        stage_operator_error=np.asarray(stage_operator_error, dtype=np.float64),
        status=np.asarray(status_code, dtype=np.int32),
        status_msg=np.asarray(status_msg),
        solver_name=np.asarray(SOLVER_NAME),
        total_seconds_ipopt=np.asarray(total_seconds_ipopt, dtype=np.float64),
        cpu_seconds_ipopt=np.asarray(cpu_seconds_ipopt, dtype=np.float64),
    )


# --- Script entry point ---
def main() -> None:
    fom = KSESystem(tsim=T_FINAL)
    x0 = load_initial_state(fom)
    x_ref = build_reference_state(fom)

    operators = build_stage_operators(fom, DT)
    stage_operator_error = verify_stage_operators(fom, operators, DT)
    model = build_pyomo_model(fom, operators, x0, x_ref)

    results, total_seconds_ipopt, cpu_seconds_ipopt = solve_model(model)
    u_opt, x_pyomo = extract_solution(model, fom)
    time_grid, x_fom = simulate_fom(fom, x0, u_opt)

    objective_value = float(pyo.value(model.objective))
    objective_components = compute_objective_components(x_pyomo, u_opt, x_ref, fom.nu)

    fig_dir = REPO_ROOT / "fig" / "FOM_OCP"
    states_path = fig_dir / "states_compare.png"
    rmse_path = fig_dir / "tracking_rmse.png"
    control_path = fig_dir / "control.png"
    final_state_path = fig_dir / "final_state_profile_fom_ocp.png"
    plot_state_comparison(time_grid, fom.x, x_pyomo, x_fom, states_path)
    plot_tracking_rmse(time_grid, x_pyomo, x_fom, x_ref, rmse_path)
    plot_control_trajectory(u_opt, T_FINAL, control_path)
    actuator_positions = fom.x[np.argmax(fom.B, axis=0)]
    plot_final_state_profile(
        x0,
        x_pyomo[-1],
        x_fom[-1],
        x_ref,
        fom.x,
        actuator_positions,
        final_state_path,
    )

    save_results(
        time_grid=time_grid,
        fom=fom,
        x0=x0,
        x_ref=x_ref,
        u_opt=u_opt,
        x_pyomo=x_pyomo,
        x_fom=x_fom,
        results=results,
        objective_value=objective_value,
        objective_components=objective_components,
        total_seconds_ipopt=total_seconds_ipopt,
        cpu_seconds_ipopt=cpu_seconds_ipopt,
        stage_operator_error=stage_operator_error,
    )


if __name__ == "__main__":
    main()
