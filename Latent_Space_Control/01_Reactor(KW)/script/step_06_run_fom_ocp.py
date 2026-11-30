from __future__ import annotations

# --- Imports and project paths ---
from math import ceil
from pathlib import Path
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
from pyomo.dae import ContinuousSet, DerivativeVar

from src.utils import compute_num_steps


# --- Experiment settings ---
DT = 1 / 60
T_FINAL = 1
N_STEPS = compute_num_steps(T_FINAL, DT)
X0 = [1.22, 438]
CA_REF = 0.95

U_MIN = -2000.0
U_MAX = 10000.0
U_INIT = 8800.0
U_PREV = None  # Optional heat input immediately before the first interval.

# Match the cost and sampling points used by the reactor ROM.
W_TRACK = DT / T_FINAL
W_TERM = 1
W_CA = 1
W_U = 1e-12
W_DU = 1e-8

FOM_CA0 = 4.0
FOM_F = 5.0
FOM_TR0 = 300.0
VOLUME = 1.0
K0 = 8.46e6
ACTIVATION_ENERGY = 5e4
GAS_CONSTANT = 8.314
DELTA_H = -1.15e4
RHO = 1000.0
CP = 0.231

COLLOCATION_POINTS = 3
REPLAY_ELEMENTS_PER_INTERVAL = 4
IPOPT_OPTIONS = {
    "max_iter": 500,
    "tol": 1e-6,
    "print_level": 5,
    "hessian_approximation": "limited-memory",
}


# --- Reactor balances and time discretization ---
def build_reactor_model(elements_per_interval: int) -> pyo.ConcreteModel:
    initial_ca, initial_tr = X0
    model = pyo.ConcreteModel(name="reactor_fom")
    model.intervals = pyo.RangeSet(0, N_STEPS - 1)
    # Integer coordinates mark control switches exactly. One unit spans DT hours.
    model.t = ContinuousSet(initialize=range(N_STEPS + 1))
    model.ca = pyo.Var(model.t, initialize=initial_ca)
    model.tr = pyo.Var(model.t, domain=pyo.PositiveReals, initialize=initial_tr)
    model.dca = DerivativeVar(model.ca, wrt=model.t)
    model.dtr = DerivativeVar(model.tr, wrt=model.t)
    model.heat = pyo.Var(model.intervals, bounds=(U_MIN, U_MAX), initialize=U_INIT)
    model.ca[0].fix(initial_ca)
    model.tr[0].fix(initial_tr)

    @model.Expression(model.t)
    def rate(m, t):
        return K0 * pyo.exp(-ACTIVATION_ENERGY / (GAS_CONSTANT * m.tr[t])) * m.ca[t] ** 2

    @model.Constraint(model.t)
    def mass_balance(m, t):
        if t == 0:
            return pyo.Constraint.Skip
        return m.dca[t] == DT * (FOM_F / VOLUME * (FOM_CA0 - m.ca[t]) - m.rate[t])

    @model.Constraint(model.t)
    def energy_balance(m, t):
        if t == 0:
            return pyo.Constraint.Skip
        # The right Radau endpoint still belongs to the interval just integrated.
        heat = m.heat[ceil(t) - 1]
        return m.dtr[t] == DT * (
            FOM_F / VOLUME * (FOM_TR0 - m.tr[t])
            - DELTA_H / (RHO * CP) * m.rate[t]
            + heat / (RHO * CP * VOLUME)
        )

    pyo.TransformationFactory("dae.collocation").apply_to(
        model, wrt=model.t, nfe=N_STEPS * elements_per_interval,
        ncp=COLLOCATION_POINTS, scheme="LAGRANGE-RADAU",
    )
    return model


# --- Optimal control problem ---
def build_ocp() -> pyo.ConcreteModel:
    if not (0.0 <= X0[0] <= 2.0 and 300.0 <= X0[1] <= 600.0):
        raise ValueError("The initial reactor state must satisfy the physical state bounds.")
    model = build_reactor_model(elements_per_interval=1)
    # Enforce the physical state bounds at the original sampling points.
    for k in range(N_STEPS + 1):
        model.ca[k].setlb(0.0)
        model.ca[k].setub(2.0)
        model.tr[k].setlb(300.0)
        model.tr[k].setub(600.0)

    def tracking(k):
        return W_CA * (model.ca[k] - CA_REF) ** 2

    # Charge tracking after each control interval and again at the terminal state.
    changes = sum((model.heat[k] - model.heat[k - 1]) ** 2 for k in range(1, N_STEPS))
    if U_PREV is not None:
        previous_heat = np.asarray(U_PREV, dtype=float).item()
        changes += (model.heat[0] - previous_heat) ** 2
    model.objective = pyo.Objective(expr=(
        W_TRACK * sum(tracking(k + 1) for k in model.intervals)
        + W_TERM * tracking(N_STEPS)
        + W_U * sum(model.heat[k] ** 2 for k in model.intervals)
        + W_DU * changes
    ))
    return model


def sampled_states(model: pyo.ConcreteModel) -> np.ndarray:
    return np.array([
        (pyo.value(model.ca[k]), pyo.value(model.tr[k])) for k in range(N_STEPS + 1)
    ])


# --- Figures and results ---
def plot_results(time_grid, x_opt, x_fom, heat) -> None:
    out_dir = REPO_ROOT / "fig" / "FOM_OCP"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    labels = ("Concentration (CA)", "Reactor temperature (Tr)")
    for i, (ax, label) in enumerate(zip(axes, labels)):
        ax.plot(time_grid, x_opt[:, i], label="Pyomo OCP")
        ax.plot(time_grid, x_fom[:, i], "--", label="Refined FOM simulation")
        if i == 0:
            ax.axhline(CA_REF, linestyle=":", color="tab:red", label="Reference")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("Time (h)")
    fig.tight_layout()
    state_path = out_dir / "states_compare_pyomo_fom.png"
    fig.savefig(state_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.stairs(heat, time_grid, baseline=None)
    ax.set(xlabel="Time (h)", ylabel="Heat input (Q)", title="Optimal reactor control")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    control_path = out_dir / "control_fom_ocp_pyomo.png"
    fig.savefig(control_path, dpi=150)
    plt.close(fig)


# --- Script entry point ---
def main() -> None:
    executable = shutil.which("ipopt", path=str(Path(sys.executable).parent)) or shutil.which("ipopt")
    if executable is None:
        raise FileNotFoundError("Install the IPOPT executable in this environment or add it to PATH.")
    solver = pyo.SolverFactory("ipopt", executable=executable)
    model = build_ocp()
    start = perf_counter()
    results = solver.solve(model, tee=True, options=IPOPT_OPTIONS)
    elapsed = perf_counter() - start
    pyo.assert_optimal_termination(results)

    heat = np.array([pyo.value(model.heat[k]) for k in model.intervals])
    x_opt = sampled_states(model)
    time_grid = np.linspace(0.0, T_FINAL, N_STEPS + 1)

    # Replay the same piecewise-constant heat inputs on a finer collocation mesh.
    replay = build_reactor_model(REPLAY_ELEMENTS_PER_INTERVAL)
    for k in replay.intervals:
        replay.heat[k].fix(heat[k])
    pyo.assert_optimal_termination(solver.solve(replay, options=IPOPT_OPTIONS))
    x_fom = sampled_states(replay)

    out_dir = REPO_ROOT / "ocp_solutions"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Preserve the time_idas key for readers of the original result format.
    np.savez(
        out_dir / "fom_ocp_reactor.npz",
        time_pyomo=time_grid, time_idas=time_grid, time_fom=time_grid,
        x0=np.asarray(X0),
        u_opt_phys=heat[:, None], x_opt_phys=x_opt, x_fom_phys=x_fom,
        dt=DT, t_final=T_FINAL, n_steps=N_STEPS, ca_ref=CA_REF,
        u_min=U_MIN, u_max=U_MAX, u_init=U_INIT, u_prev=np.nan if U_PREV is None else U_PREV,
        w_track=W_TRACK, w_term=W_TERM, w_ca=W_CA, w_u=W_U, w_du=W_DU,
        status=np.int32(0), status_msg=str(results.solver.termination_condition),
        solver_name="pyomo_ipopt_radau", objective=pyo.value(model.objective), elapsed_sec=elapsed,
    )
    plot_results(time_grid, x_opt, x_fom, heat)


if __name__ == "__main__":
    main()
