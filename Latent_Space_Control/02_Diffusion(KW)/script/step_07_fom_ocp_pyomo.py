"""Solve the full-order diffusion OCP with Pyomo and replay its controls."""

from __future__ import annotations

# --- Imports and project paths ---
from pathlib import Path
import resource
import shutil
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

from script.step_01_generate_data import DiffusionSystem, plot_control_snapshots
from script.step_04_generate_reference_state import load_reference_state
from src.utils import compute_num_steps


# --- Experiment settings ---
# Use the same time step for the OCP and the full-order simulation.
DT = 1.0
T_FINAL = 16
N_STEPS = compute_num_steps(T_FINAL, DT)

# Control bounds and initial guess for each actuator.
U_MIN = -4.5
U_MAX = 4.5
U_INIT = 0.0
U_PREV = None  # Optional scalar or vector of controls applied before the first interval.

# Weights for stage tracking, terminal tracking, control effort, and control changes.
W_TRACK = DT / T_FINAL
W_TERM = 1.0
W_U = 1e-5
W_DU = 1e-5

# --- IPOPT settings ---
IPOPT_OPTIONS = {
    "max_iter": 500,
    "tol": 1e-6,
    "print_level": 5,
    "hessian_approximation": "limited-memory",
}


# --- Reference and diffusion grid ---
def load_reference_for_fom(fom: DiffusionSystem) -> tuple[np.ndarray, np.ndarray]:
    """Load the reference patch and pack the full reference into solver order."""
    reference_patch, reference_full_grid = load_reference_state()
    if reference_patch.shape != fom.patch_shape:
        raise ValueError(
            f"Expected a reference patch with shape {fom.patch_shape}. Got {reference_patch.shape}."
        )
    grid_shape = (fom.ny, fom.nx)
    if reference_full_grid.shape != grid_shape:
        raise ValueError(
            f"Expected a full reference grid with shape {grid_shape}. Got {reference_full_grid.shape}."
        )
    return reference_patch, fom._grid_to_solver_vec(reference_full_grid)


def build_patch_indices(fom: DiffusionSystem) -> np.ndarray:
    """Return the solver indices of the patch in physical row order."""
    grid_indices = fom._solver_vec_to_grid(np.arange(fom.nx * fom.ny))
    return fom._patch_from_grid(grid_indices).ravel()


def build_actuator_row_map(fom: DiffusionSystem) -> dict[int, int]:
    """Map each actuated equation to its control index."""
    row_to_control: dict[int, int] = {}
    for control_idx in range(fom.nu):
        unit_control = np.zeros((fom.nu,), dtype=np.float64)
        unit_control[control_idx] = 1.0
        source_vec = fom._grid_to_solver_vec(fom._control_to_grid(unit_control))
        nz_rows = np.flatnonzero(source_vec)
        if nz_rows.size != 1:
            raise ValueError("Each point actuator must affect exactly one equation.")
        row_to_control[int(nz_rows[0])] = control_idx
    return row_to_control


def build_row_terms(system_matrix) -> dict[int, tuple[tuple[int, float], ...]]:
    """Collect the nonzero coefficients of each sparse matrix row."""
    system_matrix = system_matrix.tocsr()
    row_terms: dict[int, tuple[tuple[int, float], ...]] = {}
    for row_idx in range(system_matrix.shape[0]):
        start = system_matrix.indptr[row_idx]
        end = system_matrix.indptr[row_idx + 1]
        cols = system_matrix.indices[start:end]
        vals = system_matrix.data[start:end]
        row_terms[row_idx] = tuple((int(col), float(val)) for col, val in zip(cols, vals))
    return row_terms


def previous_controls(value, dim: int) -> np.ndarray:
    """Expand a scalar or flatten one value per actuator."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((dim,), float(arr), dtype=np.float64)

    arr = arr.ravel()
    if arr.size != dim:
        raise ValueError(f"Expected U_PREV to contain {dim} values. Got {arr.size}.")
    return arr


# --- Optimal control problem ---
def build_pyomo_model(
    fom: DiffusionSystem,
    system_matrix,
    boundary_mask: np.ndarray,
    reference_full: np.ndarray,
    x0_full: np.ndarray,
) -> pyo.ConcreteModel:
    """Build the Pyomo OCP with the FOM's implicit time discretization."""
    n_state = int(system_matrix.shape[0])
    patch_indices = np.sort(build_patch_indices(fom))
    interior_indices = np.flatnonzero(~boundary_mask)
    boundary_indices = np.flatnonzero(boundary_mask)
    row_terms = build_row_terms(system_matrix)
    actuator_row_map = build_actuator_row_map(fom)

    model = pyo.ConcreteModel(name="fom_ocp_pyomo")
    model.T = pyo.RangeSet(0, N_STEPS)
    model.K = pyo.RangeSet(0, N_STEPS - 1)
    model.U = pyo.RangeSet(0, fom.nu - 1)
    model.P = pyo.RangeSet(0, n_state - 1)
    model.P_interior = pyo.Set(initialize=interior_indices.tolist(), ordered=True)

    model.x = pyo.Var(model.T, model.P, initialize=0.0)
    model.u = pyo.Var(model.K, model.U, bounds=(U_MIN, U_MAX), initialize=U_INIT)

    for state_idx in range(n_state):
        model.x[0, state_idx].fix(float(x0_full[state_idx]))

    for time_idx in range(N_STEPS + 1):
        for boundary_idx in boundary_indices:
            model.x[time_idx, int(boundary_idx)].fix(0.0)

    # Each interior equation advances one time step with constant control over the interval.
    def dynamics_rule(m, k, p):
        lhs = pyo.quicksum(coeff * m.x[k + 1, state_idx] for state_idx, coeff in row_terms[int(p)])
        rhs = m.x[k, p]
        control_idx = actuator_row_map.get(int(p))
        if control_idx is not None:
            rhs += DT * m.u[k, control_idx]
        return lhs == rhs

    model.dynamics = pyo.Constraint(model.K, model.P_interior, rule=dynamics_rule)

    # Average tracking and effort over the patch cells and actuators, as in the ROM OCP.
    patch_scale = 1.0 / max(1, len(patch_indices))
    control_scale = 1.0 / max(1, fom.nu)

    stage_cost = pyo.quicksum(
        (model.x[k + 1, p] - float(reference_full[p])) ** 2
        for k in range(N_STEPS)
        for p in patch_indices
    )
    terminal_cost = pyo.quicksum(
        (model.x[N_STEPS, p] - float(reference_full[p])) ** 2
        for p in patch_indices
    )
    control_cost = pyo.quicksum(model.u[k, j] ** 2 for k in range(N_STEPS) for j in range(fom.nu))
    delta_u_cost = pyo.quicksum(
        (model.u[k, j] - model.u[k - 1, j]) ** 2
        for k in range(1, N_STEPS)
        for j in range(fom.nu)
    )
    if U_PREV is not None:
        u_prev = previous_controls(U_PREV, fom.nu)
        delta_u_cost = pyo.quicksum(
            (model.u[0, j] - float(u_prev[j])) ** 2
            for j in range(fom.nu)
        ) + delta_u_cost

    model.objective = pyo.Objective(
        expr=(
            W_TRACK * patch_scale * stage_cost
            + W_TERM * patch_scale * terminal_cost
            + W_U * control_scale * control_cost
            + W_DU * delta_u_cost
        ),
        sense=pyo.minimize,
    )

    return model


# --- IPOPT solve and full-order replay ---
def solve_model(model: pyo.ConcreteModel):
    """Solve the OCP and record the wall time and CPU time used by IPOPT."""
    executable = shutil.which("ipopt", path=str(Path(sys.executable).parent)) or shutil.which("ipopt")
    if executable is None:
        raise FileNotFoundError("Install the IPOPT executable in this environment or add it to PATH.")
    solver = pyo.SolverFactory("ipopt", executable=executable)

    cpu_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall_start = perf_counter()
    results = solver.solve(model, tee=True, options=IPOPT_OPTIONS)
    total_seconds_ipopt = perf_counter() - wall_start
    cpu_end = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_seconds_ipopt = (
        cpu_end.ru_utime
        + cpu_end.ru_stime
        - cpu_start.ru_utime
        - cpu_start.ru_stime
    )

    return results, total_seconds_ipopt, cpu_seconds_ipopt


def extract_solution(model: pyo.ConcreteModel, fom: DiffusionSystem) -> tuple[np.ndarray, np.ndarray]:
    """Extract the controls and patch trajectory in physical row order."""
    u_opt = np.asarray(
        [[pyo.value(model.u[k, j]) for j in range(fom.nu)] for k in range(N_STEPS)],
        dtype=np.float64,
    )
    patch_indices = build_patch_indices(fom)
    x_patch = np.asarray(
        [[pyo.value(model.x[k, p]) for p in patch_indices] for k in range(N_STEPS + 1)],
        dtype=np.float64,
    )
    return u_opt, x_patch


def simulate_fom_with_optimal_control(
    fom: DiffusionSystem,
    x0_grid: np.ndarray,
    u_opt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay the optimized controls with the full-order simulator."""
    controls = {
        "t": np.linspace(0.0, T_FINAL, num=N_STEPS, endpoint=False, dtype=np.float64),
        "u": u_opt,
    }
    time_grid, x_patch, _ = fom.simulateModel(x0_grid, controls, ts=DT)
    return time_grid, x_patch


# --- Figures ---
def plot_terminal_comparison(
    reference_patch: np.ndarray,
    terminal_patch_opt: np.ndarray,
    terminal_patch_fom: np.ndarray,
    out_path: Path,
) -> None:
    """Compare the reference with the final states on a shared color scale."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fields = (
        ("Reference", reference_patch),
        ("Pyomo final state", terminal_patch_opt),
        ("FOM final state", terminal_patch_fom),
    )

    vmin = min(float(np.min(field)) for _, field in fields)
    vmax = max(float(np.max(field)) for _, field in fields)

    image_handle = None
    for ax, (title, field) in zip(axes, fields):
        image_handle = ax.imshow(field, cmap="inferno", origin="lower", vmin=vmin, vmax=vmax)
        ax.set(title=title, xticks=[], yticks=[])

    fig.tight_layout(rect=(0.0, 0.0, 0.92, 1.0))
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(image_handle, cax=cbar_ax)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tracking_error(
    time_grid: np.ndarray,
    x_patch_fom: np.ndarray,
    reference_patch: np.ndarray,
    out_path: Path,
) -> None:
    """Plot the patch tracking RMSE over time."""
    rmse = np.sqrt(np.mean((x_patch_fom - reference_patch.ravel()) ** 2, axis=1))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(time_grid, rmse, linewidth=2.0)
    ax.set(xlabel="Time", ylabel="RMSE", title="Patch tracking error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --- Solution export ---
def save_results(
    time_grid: np.ndarray,
    reference_patch: np.ndarray,
    u_opt: np.ndarray,
    x_patch_pyomo: np.ndarray,
    x_patch_fom: np.ndarray,
    solver_status,
    termination,
    objective_value: float,
    total_seconds_ipopt: float,
    cpu_seconds_ipopt: float,
) -> None:
    """Save the trajectories and solver diagnostics for the control comparison."""
    out_dir = REPO_ROOT / "ocp_solutions"
    out_dir.mkdir(parents=True, exist_ok=True)

    termination_text = str(termination)
    solver_status_text = str(solver_status)
    status_code = 0 if termination_text.lower() == "optimal" else 1
    status_msg = f"solver={solver_status_text}; termination={termination_text}"

    out_path = out_dir / "fom_ocp_pyomo_result.npz"
    np.savez(
        out_path,
        time=time_grid,
        x_ref_patch=reference_patch,
        x_patch_pyomo=x_patch_pyomo,
        x_patch_fom=x_patch_fom,
        u_opt_phys=u_opt,
        status=np.asarray(status_code, dtype=np.int32),
        status_msg=np.asarray(status_msg),
        solver_name=np.asarray("ipopt"),
        objective=np.asarray(objective_value, dtype=np.float64),
        total_seconds_ipopt=np.asarray(total_seconds_ipopt, dtype=np.float64),
        cpu_seconds_ipopt=np.asarray(cpu_seconds_ipopt, dtype=np.float64),
    )


# --- Script entry point ---
def main() -> None:
    fom = DiffusionSystem(tsim=T_FINAL)

    x0_grid = np.zeros((fom.ny, fom.nx), dtype=np.float64)
    x0_full = fom._grid_to_solver_vec(x0_grid)
    reference_patch, reference_full = load_reference_for_fom(fom)

    system_matrix, boundary_mask = fom._build_system_matrix(DT)
    model = build_pyomo_model(
        fom=fom,
        system_matrix=system_matrix,
        boundary_mask=boundary_mask,
        reference_full=reference_full,
        x0_full=x0_full,
    )

    results, total_seconds_ipopt, cpu_seconds_ipopt = solve_model(model)
    u_opt, x_patch_pyomo = extract_solution(model, fom)
    time_grid, x_patch_fom = simulate_fom_with_optimal_control(fom, x0_grid, u_opt)

    figure_dir = REPO_ROOT / "fig" / "FOM_OCP"
    figure_dir.mkdir(parents=True, exist_ok=True)
    terminal_fig_path = figure_dir / "terminal_compare.png"
    control_fig_path = figure_dir / "control_snapshots.png"
    plot_terminal_comparison(
        reference_patch,
        x_patch_pyomo[-1].reshape(fom.patch_shape),
        x_patch_fom[-1].reshape(fom.patch_shape),
        terminal_fig_path,
    )
    plot_tracking_error(time_grid, x_patch_fom, reference_patch, figure_dir / "tracking_rmse.png")
    plot_control_snapshots(u_opt, fom, control_fig_path)

    solver_status = getattr(results.solver, "status", "unknown")
    termination = getattr(results.solver, "termination_condition", "unknown")
    objective_value = float(pyo.value(model.objective))
    save_results(
        time_grid,
        reference_patch,
        u_opt,
        x_patch_pyomo,
        x_patch_fom,
        solver_status,
        termination,
        objective_value,
        total_seconds_ipopt,
        cpu_seconds_ipopt,
    )


if __name__ == "__main__":
    main()
