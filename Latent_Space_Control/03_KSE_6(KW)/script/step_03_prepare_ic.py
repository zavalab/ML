"""Prepare a reproducible initial condition for the KSE control studies."""

# --- Imports and project paths ---
from pathlib import Path

import h5py
import numpy as np

from step_01_generate_data import KSESystem

REPO_ROOT = Path(__file__).resolve().parents[1]
IC_PATH = REPO_ROOT / "data" / "ic_FOM.h5"


# --- Warm-up settings ---
WARMUP_DT = 0.05  # Integration time step during warm-up.
WARMUP_STEPS = 2000  # Number of uncontrolled steps toward the attractor.
RANDOM_AMPLITUDE = 0.5  # Amplitude of the random initial field.
SEED = 1  # Seed for reproducing the random field.


# --- Script entry point ---
def main() -> None:
    # Draw a random field and evolve it with all actuators set to zero.
    fom = KSESystem()
    rng = np.random.default_rng(SEED)
    random_state = fom.random_initial_condition(amplitude=RANDOM_AMPLITUDE, rng=rng)
    x0 = fom.warmup(
        random_state,
        warmup_steps=WARMUP_STEPS,
        ts=WARMUP_DT,
        action=np.zeros(fom.nu),
    )

    # Save the warmed-up field, model dimensions, and warm-up metadata.
    IC_PATH.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(IC_PATH, "w") as hf:
        hf.attrs["ts"] = WARMUP_DT
        hf.attrs["ns"] = fom.ns
        hf.attrs["nu"] = fom.nu
        hf.attrs["warmup_steps"] = WARMUP_STEPS
        hf.attrs["seed"] = SEED
        hf.create_dataset("x0", data=x0.astype(np.float32), compression="lzf")

    print("Done")


if __name__ == "__main__":
    main()
