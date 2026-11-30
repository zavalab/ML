"""Generate and plot the reference state for the diffusion OCP."""

from __future__ import annotations

# --- Imports and project paths ---
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from script.step_01_generate_data import DiffusionSystem

REFERENCE_FILE = Path("ocp_solutions/reference_state.npz")
FIGURE_FILE = Path("fig/reference_state/reference_state.png")


# --- Reference settings ---
# Sigma controls the Gaussian width on the normalized patch coordinates [-1, 1].
# The state limits set the minimum and maximum values after normalization.
REF_SIGMA = 1
REF_STATE_MIN = 0.0
REF_STATE_MAX = 0.6


# --- Reference field construction ---
def build_reference_patch(
    patch_shape: tuple[int, int],
    state_min: float,
    state_max: float,
    sigma: float = REF_SIGMA,
) -> np.ndarray:
    """Build a centered Gaussian on the interior patch and rescale its values."""
    rows, cols = patch_shape
    y = np.linspace(-1.0, 1.0, rows, dtype=np.float64)
    x = np.linspace(-1.0, 1.0, cols, dtype=np.float64)
    radius_squared = x**2 + y[:, None]**2
    pattern = np.exp(-radius_squared / (2.0 * sigma**2))
    pattern_min = pattern.min()
    pattern = (pattern - pattern_min) / (pattern.max() - pattern_min)
    return state_min + (state_max - state_min) * pattern


def build_reference_full_grid(fom: DiffusionSystem, reference_patch: np.ndarray) -> np.ndarray:
    """Embed the interior patch in the full-order grid with zeros outside it."""
    full_grid = np.zeros((fom.ny, fom.nx), dtype=np.float64)
    full_grid[fom.patch_slice, fom.patch_slice] = reference_patch
    return full_grid


# --- Reference file I/O ---
def save_reference_state(
    reference_patch: np.ndarray,
    reference_full_grid: np.ndarray,
    state_min: float,
    state_max: float,
    sigma: float,
) -> None:
    """Save both reference arrays and the parameters used to generate them."""
    out_path = REPO_ROOT / REFERENCE_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        x_ref_patch=np.asarray(reference_patch, dtype=np.float64),
        x_ref_full_grid=np.asarray(reference_full_grid, dtype=np.float64),
        state_min=np.asarray(state_min, dtype=np.float64),
        state_max=np.asarray(state_max, dtype=np.float64),
        sigma=np.asarray(sigma, dtype=np.float64),
    )


def load_reference_state() -> tuple[np.ndarray, np.ndarray]:
    """Load the saved patch and full-grid references for the FOM OCP."""
    data_path = REPO_ROOT / REFERENCE_FILE
    if not data_path.exists():
        raise FileNotFoundError(
            f"Reference file not found: {data_path}. "
            "Run script/step_04_generate_reference_state.py first."
        )

    with np.load(data_path, allow_pickle=False) as payload:
        if "x_ref_patch" not in payload or "x_ref_full_grid" not in payload:
            raise KeyError(
                f"Reference file {data_path} must contain 'x_ref_patch' and 'x_ref_full_grid'."
            )
        reference_patch = np.asarray(payload["x_ref_patch"], dtype=np.float64)
        reference_full_grid = np.asarray(payload["x_ref_full_grid"], dtype=np.float64)

    return reference_patch, reference_full_grid


# --- Reference figure ---
def plot_reference_state(reference_patch: np.ndarray, out_path: Path) -> None:
    """Save a heatmap of the interior reference patch."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(reference_patch, cmap="inferno", origin="lower")
    ax.set_title("Reference State")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --- Script entry point ---
def main() -> None:
    fom = DiffusionSystem()
    reference_patch = build_reference_patch(fom.patch_shape, REF_STATE_MIN, REF_STATE_MAX, REF_SIGMA)
    reference_full_grid = build_reference_full_grid(fom, reference_patch)
    save_reference_state(reference_patch, reference_full_grid, REF_STATE_MIN, REF_STATE_MAX, REF_SIGMA)
    plot_reference_state(reference_patch, REPO_ROOT / FIGURE_FILE)
    print("Done")


if __name__ == "__main__":
    main()
