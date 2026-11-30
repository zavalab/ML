# --- Imports and project paths ---

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import (
    CheckpointRow,
    append_sweep_row,
    load_trajectory_data,
    print_checkpoint_summary,
    read_training_summary,
)


# --- Model and training configuration ---


def create_example(n=(256, 64), n_z=10, n_d=True, act="elu"):
    # n gives the hidden-layer widths in encoder order. act is the activation
    # for those layers, such as ELU, and controls their nonlinearity. When n_d
    # is True, the decoder mirrors the encoder's hidden layers in reverse order.
    # False gives the decoder a single trainable linear output layer.
    layers = [{"nodes": int(nodes), "activation": act} for nodes in n]
    opts = {
        # Model dimensions and architecture
        # Physical state features per snapshot. Use the KSE field values at
        # the 80 points of the periodic spatial grid.
        "n_x": 80,
        # Control channels per snapshot. One for each of the six Gaussian actuators.
        "n_u": 6,
        # Number of latent coordinates. This sets the width of the encoder
        # output, the size of the latent dynamics, and the decoder's input size.
        "n_z": int(n_z),
        # Maps each physical state to its latent representation.
        # The final layer has n_z linear outputs.
        "encoder": {"layers": layers},
        # Maps latent coordinates back to physical states.
        # The final layer has n_x linear outputs.
        "decoder": {"layers": layers[::-1] if n_d else ()},
        # False uses a diagonal linear state term and an additive control term.
        # True adds a learned interaction matrix per control channel, so the
        # latent state transition itself also depends on the applied control.
        "bilinear": False,

        # Training duration and loss terms
        # Number of passes through the training batches for each architecture.
        "epochs": 3000,
        # Weights in order for reconstruction, one-step prediction, multi-step
        # prediction, and L1 regularization of trainable parameters. Reconstruction
        # compares decoded states with the original states. One-step prediction
        # encodes the measured state at each transition. Multi-step prediction
        # starts from the first measured state and rolls forward in latent space
        # using the measured inputs. Both prediction terms compare the decoded
        # predictions with the measured future states. The L1 term penalizes the
        # average absolute value of the trainable parameters. Set a term's
        # weight to zero to remove its contribution to the total loss.
        "loss_weights": (1.0, 1.0, 1.0, 1e-6),

        # Time windows, learning rate, and batches
        # Snapshots per contiguous, non-overlapping window. A window supplies
        # num_steps_time - 1 state transitions for the multi-step rollout.
        # Discard the trailing snapshots of each trajectory that cannot fill a window.
        "num_steps_time": 30,
        # Initial Adam learning rate. Controls the scale of parameter updates.
        # The decay settings below reduce it during training.
        "lr": 1e-3,
        # Multiply the learning rate by this factor at each decay boundary.
        "lr_decay_factor": 0.1,
        # Fractions of completed epochs that trigger decay. With 3000 epochs,
        # Adam starts using the reduced rates after 900 and 2400 epochs.
        "lr_decay_boundaries": (0.3, 0.8),
        # Windows per batch. Each optimizer update uses one complete training
        # batch. The dataset discards pooled windows that cannot fill a batch.
        "batch_size": 60,

        # Dataset split and shuffling
        # Target validation fraction applied to the number of complete batches.
        # A single initial permutation assigns windows to the splits, so one
        # trajectory can contribute to multiple splits. When validation has at
        # least one batch, it uses the same windows in the same order each epoch.
        "split_val": 0.3,
        # Target test fraction. Test receives batches left after allocating training
        # and validation, so rounding can leave a test batch even at 0.0.
        # Test keeps a fixed order. The fitting loop uses only train and validation.
        "split_test": 0.0,
        # Retain each split's windows in RAM as the dataset is consumed, before
        # shuffling and batching. This trades memory for reuse across epochs.
        "cache_dataset": True,
        # Training shuffle buffer capacity as a fraction of the training set,
        # rounded up to whole batches. 1.0 covers the full training set.
        # 0.0 skips reshuffling after the initial split.
        "shuffle_buffer_fraction": 1.0,

        # Checkpoints and preprocessing
        # Maximum saved checkpoints to retain per run. Rank by validation loss
        # and break ties by training loss. With an empty validation set, use
        # training loss alone.
        "keep_top_k": 1,
        # Random seed for model initialization, the initial window permutation,
        # and the training shuffle at each epoch.
        "seed": 42,
        # Booleans in (states, controls) order. Each enabled scaler maps each
        # feature to [0, 1] using extrema from all trajectories before splitting.
        "scale": (True, True),
    }

    # --- HDF5 input ---
    # step_01_generate_data.py writes the file described below.
    # Store one complete trajectory in each top-level group. Use zero-padded
    # names such as scenario_000 to preserve the order when sorting.
    #
    # data/data_FOM.h5
    #   scenario_000/
    #     x_t  (80, T)  the spatial field in each column
    #     u_t  (7, T)  time followed by the six actuator inputs
    #   scenario_001/
    #     ...
    #
    # T is the common number of snapshots per trajectory. Store x_t as an
    # (n_x, T) array and u_t as a (1 + n_u, T) array, with one column per
    # snapshot and finite numeric values. The generator uses float32 and LZF
    # compression. Keep state and actuator row order consistent across groups.
    # Use increasing, evenly spaced timestamps on the same sampling grid.
    # Column k contains x[k] and the input u[k] applied from time[k] toward
    # time[k + 1]. Repeat the last applied input at the final timestamp so
    # that x_t and u_t have the same number of columns.
    #
    # With h5file open for writing via h5py, repeat this for each trajectory.
    # Use NumPy arrays states (T, n_x), controls (T, n_u), and time (T,).
    # group = h5file.create_group(f"scenario_{trajectory_index:03d}")
    # group.create_dataset("x_t", data=states.T)
    # group.create_dataset("u_t", data=np.vstack((time, controls.T)))
    # Keep the data in physical units and use HDF5 attributes for metadata.
    #
    # The loader skips the time row and returns arrays with shape
    # (trajectory, snapshot, feature). The training routine then builds
    # windows. Each trajectory must contain at least num_steps_time snapshots,
    # and the pooled windows must fill at least one complete batch.
    dataX_raw, dataU_raw = load_trajectory_data(REPO_ROOT / "data" / "data_FOM.h5")
    return opts, dataX_raw, dataU_raw


# --- Training a single architecture ---


def run_training(n=(256, 64), n_z=10, *, summary_rows: list[CheckpointRow] | None = None):
    from src.training import run_example

    opts, dataX_raw, dataU_raw = create_example(n=n, n_z=n_z)

    return run_example(opts, dataX_raw, dataU_raw, summary_rows=summary_rows)


# --- Architecture sweep ---


if __name__ == "__main__":
    # Train one model for each pair of latent dimension and encoder widths.
    # sweep_nz lists the latent sizes. Each tuple in sweep_n defines an encoder.
    sweep_nz = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    sweep_n = [
        (64, 128, 64),
        (128, 192, 128),
        (128, 256, 128),
        (128, 192, 192, 128),
    ]
    # Append the metrics from each run's best epoch to the sweep CSV.
    results_path = REPO_ROOT / "mylog" / "training_sweep_results.csv"

    summary_rows: list[CheckpointRow] = []
    for n_z in sweep_nz:
        for n in sweep_n:
            print(f"\n=== Running training with n_z={n_z}, n={n} ===")
            log_path = run_training(n=n, n_z=n_z, summary_rows=summary_rows)
            metrics = read_training_summary(log_path)
            append_sweep_row(results_path, n_z, n, metrics)

    print_checkpoint_summary("Training Summary", summary_rows, REPO_ROOT)
