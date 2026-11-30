import csv
import datetime
import os
import random
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from src.tf_runtime import configure_tensorflow_env

configure_tensorflow_env()
import tensorflow as tf

from src.model import KoopmanModel, np_dtype_f
from src.utils import (
    CKPT_DIRNAME,
    CheckpointRow,
    format_repo_path,
    get_options_path,
    get_scalers_path,
    print_checkpoint_summary,
    save_options,
    save_scalers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _format_summary_value(value):
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.2e}"
    return str(value)


def _format_metric_value(metric_name, value):
    try:
        scalar = float(np.asarray(value).reshape(-1)[0])
        precision = 4 if metric_name in ("loss", "val_loss") else 2
        return f"{scalar:.{precision}e}"
    except (TypeError, ValueError, IndexError):
        return str(value)


def _metric_to_float(value):
    return float(np.asarray(value).reshape(-1)[0])


def _format_repo_summary_path(path_value):
    return format_repo_path(path_value or "none", REPO_ROOT)


def _build_metric_line(logs, metric_names, label_width):
    parts = []
    for metric_name in metric_names:
        if metric_name not in logs:
            continue
        parts.append(f"{metric_name:<{label_width}}: {_format_metric_value(metric_name, logs[metric_name])}")
    return " - ".join(parts)


def _build_paired_metric_summary_lines(logs, train_metrics, val_metrics, label_width, column_gap=4):
    single_column_width = label_width + 2 + len(_format_metric_value("loss", 0.0))
    lines = []

    for train_metric_name, val_metric_name in zip(train_metrics, val_metrics):
        left = ""
        right = ""

        if train_metric_name in logs:
            left = f"{train_metric_name:<{label_width}}: {_format_metric_value(train_metric_name, logs[train_metric_name])}"
        if val_metric_name in logs:
            right = f"{val_metric_name:<{label_width}}: {_format_metric_value(val_metric_name, logs[val_metric_name])}"

        if left and right:
            lines.append(f"{left:<{single_column_width}}{' ' * column_gap}{right}")
        elif left:
            lines.append(left)
        elif right:
            lines.append(right)

    return lines


def _normalize_shuffle_fraction(shuffle_fraction):
    try:
        shuffle_fraction = float(shuffle_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"shuffle_buffer_fraction debe ser numerico, recibido: {shuffle_fraction!r}") from exc

    return min(max(shuffle_fraction, 0.0), 1.0)


def _estimate_shuffle_buffer_batches(train_batches, shuffle_fraction):
    if train_batches <= 0:
        return 0

    shuffle_fraction = _normalize_shuffle_fraction(shuffle_fraction)
    if shuffle_fraction == 0.0:
        return 0
    return max(1, int(np.ceil(shuffle_fraction * train_batches)))


def _concat_batch(x_batch, u_batch):
    return tf.concat((x_batch, u_batch), axis=2)


def _normalize_seed(seed):
    if seed is None:
        return None

    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seed debe ser un entero o None, recibido: {seed!r}") from exc

    if seed < 0:
        raise ValueError(f"seed debe ser >= 0, recibido: {seed}")

    return seed


def _set_global_seed(seed):
    seed = _normalize_seed(seed)
    if seed is None:
        return None

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    return seed


def _parse_lr_schedule_options(opts):
    has_factor = "lr_decay_factor" in opts
    has_boundaries = "lr_decay_boundaries" in opts
    if not has_factor and not has_boundaries:
        return None
    if has_factor != has_boundaries:
        raise KeyError(
            "lr_decay_factor y lr_decay_boundaries deben definirse juntos."
        )

    factor = float(opts["lr_decay_factor"])
    boundaries = tuple(float(value) for value in opts["lr_decay_boundaries"])
    if not 0.0 < factor < 1.0:
        raise ValueError(
            f"lr_decay_factor debe estar en (0, 1), recibido: {factor}"
        )
    if not boundaries:
        raise ValueError("lr_decay_boundaries debe contener al menos una frontera.")
    if any(value <= 0.0 or value >= 1.0 for value in boundaries):
        raise ValueError(
            "Cada valor de lr_decay_boundaries debe estar en (0, 1). "
            f"Recibido: {boundaries}"
        )
    if any(right <= left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError(
            "lr_decay_boundaries debe estar estrictamente ordenado. "
            f"Recibido: {boundaries}"
        )
    return factor, boundaries


def _build_lr_scheduler(opts):
    schedule_options = _parse_lr_schedule_options(opts)
    if schedule_options is None:
        return None

    factor, boundaries = schedule_options
    initial_lr = float(opts["lr"])
    total_epochs = int(opts["epochs"])

    def schedule(epoch, current_lr):
        del current_lr
        completed_fraction = float(epoch) / total_epochs
        num_decays = sum(completed_fraction >= boundary for boundary in boundaries)
        return initial_lr * factor**num_decays

    return tf.keras.callbacks.LearningRateScheduler(schedule, verbose=0)


def _validate_training_options(opts, dataX_raw, dataU_raw):
    required_keys = (
        "n_x",
        "n_u",
        "n_z",
        "epochs",
        "loss_weights",
        "num_steps_time",
        "lr",
        "batch_size",
        "split_val",
        "split_test",
        "scale",
    )
    missing = [key for key in required_keys if key not in opts]
    if missing:
        raise KeyError(f"Faltan opciones obligatorias de entrenamiento: {missing}")

    n_x = int(opts["n_x"])
    n_u = int(opts["n_u"])
    n_z = int(opts["n_z"])
    epochs = int(opts["epochs"])
    batch_size = int(opts["batch_size"])
    len_time = int(opts["num_steps_time"])
    lr = float(opts["lr"])
    split_val = float(opts["split_val"])
    split_test = float(opts["split_test"])
    loss_weights = tuple(opts["loss_weights"])
    scale = tuple(opts["scale"])

    if n_x < 1:
        raise ValueError(f"n_x debe ser >= 1, recibido: {n_x}")
    if n_u < 1:
        raise ValueError(f"n_u debe ser >= 1, recibido: {n_u}")
    if n_z < 1:
        raise ValueError(f"n_z debe ser >= 1, recibido: {n_z}")
    if epochs < 1:
        raise ValueError(f"epochs debe ser >= 1, recibido: {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size debe ser >= 1, recibido: {batch_size}")
    if len_time < 2:
        raise ValueError(f"num_steps_time debe ser >= 2, recibido: {len_time}")
    if lr <= 0.0:
        raise ValueError(f"lr debe ser positivo, recibido: {lr}")
    if split_val < 0.0 or split_test < 0.0:
        raise ValueError(
            f"split_val y split_test deben ser >= 0. Recibidos: split_val={split_val}, split_test={split_test}"
        )
    if split_val + split_test >= 1.0:
        raise ValueError(
            "split_val + split_test debe ser < 1 para dejar al menos una fraccion de entrenamiento."
        )
    if len(loss_weights) != 4:
        raise ValueError(f"loss_weights debe tener 4 componentes, recibido: {loss_weights}")
    if len(scale) != 2:
        raise ValueError(f"scale debe tener 2 componentes, recibido: {scale}")

    _parse_lr_schedule_options(opts)
    _normalize_seed(opts.get("seed"))
    keep_top_k = int(opts.get("keep_top_k", 1))
    if keep_top_k < 1:
        raise ValueError(f"keep_top_k debe ser >= 1, recibido: {keep_top_k}")

    if dataX_raw.ndim != 3 or dataU_raw.ndim != 3:
        raise ValueError(
            f"dataX_raw y dataU_raw deben ser arreglos 3D. Recibidos: {dataX_raw.shape}, {dataU_raw.shape}"
        )
    if dataX_raw.shape[0] != dataU_raw.shape[0] or dataX_raw.shape[1] != dataU_raw.shape[1]:
        raise ValueError(
            "dataX_raw y dataU_raw deben coincidir en numero de trayectorias y longitud temporal. "
            f"Recibidos: {dataX_raw.shape}, {dataU_raw.shape}"
        )
    if dataX_raw.shape[2] != n_x:
        raise ValueError(f"dataX_raw tiene {dataX_raw.shape[2]} estados, pero opts['n_x']={n_x}")
    if dataU_raw.shape[2] != n_u:
        raise ValueError(f"dataU_raw tiene {dataU_raw.shape[2]} entradas, pero opts['n_u']={n_u}")
    if dataX_raw.shape[1] < len_time:
        raise ValueError(
            f"num_steps_time={len_time} excede la longitud temporal disponible {dataX_raw.shape[1]}"
        )


def _build_split_dataset(
    x_data,
    u_data,
    batch_size,
    cache_enabled,
    shuffle_buffer_samples=0,
    shuffle_seed=None,
):
    dataset = tf.data.Dataset.from_tensor_slices((x_data, u_data))

    # Cachea el dataset base antes del shuffle para mantener el rebarajado por epoca.
    if cache_enabled:
        dataset = dataset.cache()

    if shuffle_buffer_samples > 0:
        dataset = dataset.shuffle(
            buffer_size=shuffle_buffer_samples,
            seed=shuffle_seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.map(_concat_batch, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def _build_training_log_path(best_checkpoint_path, run_id):
    log_dir = REPO_ROOT / "mylog"
    log_dir.mkdir(parents=True, exist_ok=True)

    if best_checkpoint_path is None:
        return log_dir / f"ckpt_{run_id}.mylog"

    checkpoint_path = Path(best_checkpoint_path)
    if checkpoint_path.name.endswith(".weights.h5"):
        base_name = checkpoint_path.name[:-len(".weights.h5")]
    else:
        base_name = checkpoint_path.stem
    return log_dir / f"{base_name}.mylog"


def _build_best_val_loss_history_path(run_id):
    log_dir = REPO_ROOT / "mylog"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{run_id}_best_val_loss.csv"


def _get_best_epoch_index(history_dict):
    val_hist = history_dict.get("val_loss", [])
    loss_hist = history_dict.get("loss", [])

    if val_hist:
        return min(
            range(len(val_hist)),
            key=lambda idx: (val_hist[idx], loss_hist[idx] if idx < len(loss_hist) else float("inf")),
        )
    if loss_hist:
        return min(range(len(loss_hist)), key=lambda idx: loss_hist[idx])
    return None


def _get_best_epoch_metrics(history_dict, best_epoch_idx):
    return {
        metric_name: metric_values[best_epoch_idx]
        for metric_name, metric_values in history_dict.items()
        if best_epoch_idx < len(metric_values)
    }


def _build_artifact_summary_lines(best_checkpoint_path, log_path, best_history_path=None):
    best_scalers_path = get_scalers_path(best_checkpoint_path) if best_checkpoint_path is not None else None
    best_options_path = get_options_path(best_checkpoint_path) if best_checkpoint_path is not None else None
    return [
        "",
        f"best_checkpoint: {_format_repo_summary_path(best_checkpoint_path)}",
        f"best_scalers: {_format_repo_summary_path(best_scalers_path)}",
        f"best_options: {_format_repo_summary_path(best_options_path)}",
        f"training_log: {_format_repo_summary_path(log_path)}",
        f"best_val_loss_history: {_format_repo_summary_path(best_history_path)}",
    ]


def _build_run_summary_lines(
    opts,
    run_id,
    raw_trajectories,
    raw_time_steps,
    raw_windows,
    effective_windows,
    dropped_windows,
    train_batches,
    val_batches,
    test_batches,
    num_trainable_parameters,
    training_duration_s,
):
    summary_lines = ["Training summary", "================"]
    summary_lines.append(f"run_id: {run_id}")
    for key, value in opts.items():
        summary_lines.append(f"{key}: {_format_summary_value(value)}")
    summary_lines.append(f"raw_trajectories: {raw_trajectories}")
    summary_lines.append(f"raw_time_steps: {raw_time_steps}")
    summary_lines.append(f"raw_windows: {raw_windows}")
    summary_lines.append(f"effective_windows: {effective_windows}")
    summary_lines.append(f"dropped_windows: {dropped_windows}")
    summary_lines.append(f"train_batches_per_epoch: {train_batches}")
    summary_lines.append(f"val_batches_per_epoch: {val_batches}")
    summary_lines.append(f"test_batches: {test_batches}")
    summary_lines.append(f"num_trainable_parameters: {num_trainable_parameters}")
    summary_lines.append(f"training_duration_s: {training_duration_s:.3f}")
    return summary_lines


def _append_best_epoch_summary(summary_lines, history_dict, aligned_epoch_logger):
    best_epoch_idx = _get_best_epoch_index(history_dict)

    summary_lines.append("")
    if best_epoch_idx is None:
        summary_lines.append("best_epoch: not available")
        return

    summary_lines.append(f"best_epoch: {best_epoch_idx + 1}")
    best_epoch_metrics = _get_best_epoch_metrics(history_dict, best_epoch_idx)
    summary_lines.extend(
        _build_paired_metric_summary_lines(
            best_epoch_metrics,
            aligned_epoch_logger.train_metrics,
            aligned_epoch_logger.val_metrics,
            aligned_epoch_logger.label_width,
        )
    )

    remaining_metrics = [
        metric_name for metric_name in history_dict.keys()
        if metric_name not in aligned_epoch_logger.train_metrics
        and metric_name not in aligned_epoch_logger.val_metrics
        and metric_name in best_epoch_metrics
    ]
    for metric_name in remaining_metrics:
        summary_lines.append(f"{metric_name}: {_format_summary_value(best_epoch_metrics[metric_name])}")


def _log_dataset_summary(
        num_samples,
        num_batches,
        train_batches,
        val_batches,
        test_batches,
        opts,
        shuffle_buffer_fraction,
        shuffle_buffer_batches,
        cache_enabled,
):
    split_train = 1.0 - opts["split_val"] - opts["split_test"]

    print("\nDataset split summary")
    print("=====================")
    print(f"dataset_samples: {num_samples}")
    print(f"total_batches: {num_batches}")
    print(f"len(train_ds): {train_batches}")
    print(f"len(val_ds): {val_batches}")
    print(f"len(test_ds): {test_batches}")
    print(f"split_train: {split_train:g}")
    print(f"split_val: {opts['split_val']:g}")
    print(f"split_test: {opts['split_test']:g}")
    print(f"cache_enabled: {cache_enabled}")
    print(f"shuffle_buffer_fraction: {shuffle_buffer_fraction:g}")
    print(f"shuffle_buffer_batches: {shuffle_buffer_batches}")

    if opts["split_val"] > 0 and val_batches == 0:
        raise ValueError(
            "Validation dataset is empty after batching. "
            f"Requested split_val={opts['split_val']}, total_batches={num_batches}, "
            f"batch_size={opts['batch_size']}. Reduce batch_size o ajusta los splits."
        )


class DualBestCheckpoint(tf.keras.callbacks.Callback):
    history_metrics = (
        "loss",
        "loss_recon",
        "loss_single",
        "loss_multi",
        "loss_reg",
        "val_loss",
        "val_loss_recon",
        "val_loss_single",
        "val_loss_multi",
        "val_loss_reg",
    )

    def __init__(
        self,
        filepath_pattern,
        keep_top_k=2,
        scalerX=None,
        scalerU=None,
        opts=None,
        best_history_path=None,
    ):
        super().__init__()
        self.filepath_pattern = filepath_pattern
        self.keep_top_k = keep_top_k
        self.scalerX = scalerX
        self.scalerU = scalerU
        self.opts = None if opts is None else dict(opts)
        self.best_history_path = None if best_history_path is None else Path(best_history_path)
        self.best_loss = np.inf
        self.best_val_loss = np.inf
        self.last_saved_path = None
        self.saved = []

    def _metric_to_history_value(self, logs, metric_name):
        value = logs.get(metric_name)
        if value is None:
            return ""
        try:
            return f"{_metric_to_float(value):.16g}"
        except (TypeError, ValueError, IndexError):
            return str(value)

    def _append_best_history_row(self, epoch, logs):
        if self.best_history_path is None:
            return

        self.best_history_path.parent.mkdir(parents=True, exist_ok=True)
        file_has_content = self.best_history_path.exists() and self.best_history_path.stat().st_size > 0
        fieldnames = ("epoch", *self.history_metrics)
        row = {"epoch": int(epoch)}
        for metric_name in self.history_metrics:
            row[metric_name] = self._metric_to_history_value(logs, metric_name)

        with open(self.best_history_path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not file_has_content:
                writer.writeheader()
            writer.writerow(row)

    def _save_checkpoint_artifacts(self, path):
        self.model.save_weights(path)
        save_scalers(path, self.scalerX, self.scalerU)
        if self.opts is not None:
            save_options(path, self.opts)

    def _register_saved_checkpoint(self, path, loss, val_loss, epoch):
        self.last_saved_path = path
        self.saved.append(
            {"path": path, "loss": float(loss), "val_loss": float(val_loss), "epoch": int(epoch)}
        )
        self._prune()

    def _prune(self):
        # Conserva solo los mejores K checkpoints ordenados por (val_loss, loss).
        self.saved.sort(key=lambda item: (item["val_loss"], item["loss"]))
        while len(self.saved) > self.keep_top_k:
            drop = self.saved.pop(-1)
            if os.path.exists(drop["path"]):
                os.remove(drop["path"])
            scalers_path = get_scalers_path(drop["path"])
            if os.path.exists(scalers_path):
                os.remove(scalers_path)
            options_path = get_options_path(drop["path"])
            if os.path.exists(options_path):
                os.remove(options_path)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get("loss")
        val_loss = logs.get("val_loss")
        if loss is None:
            return

        # Si no hay validacion, usa solo la perdida de entrenamiento.
        if val_loss is None:
            loss_scalar = _metric_to_float(loss)
            if loss_scalar < self.best_loss - 1e-12:
                self.best_loss = loss_scalar
                path = self.filepath_pattern.format(epoch=epoch + 1)
                self._save_checkpoint_artifacts(path)
                self._register_saved_checkpoint(path, loss_scalar, np.inf, epoch + 1)
            return

        loss_scalar = _metric_to_float(loss)
        val_loss_scalar = _metric_to_float(val_loss)
        eps = 1e-12
        better_val = val_loss_scalar < (self.best_val_loss - eps)
        same_val = abs(val_loss_scalar - self.best_val_loss) <= eps
        better_loss_on_tie = same_val and (loss_scalar < self.best_loss - eps)

        if better_val or better_loss_on_tie:
            self.best_loss = loss_scalar
            self.best_val_loss = val_loss_scalar
            path = self.filepath_pattern.format(epoch=epoch + 1)
            self._save_checkpoint_artifacts(path)
            self._register_saved_checkpoint(path, loss_scalar, val_loss_scalar, epoch + 1)
            if better_val:
                self._append_best_history_row(epoch + 1, logs)

    def on_train_end(self, logs=None):
        del logs
        # Salvaguarda final al terminar el entrenamiento.
        self._prune()


class AlignedEpochLogger(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.train_metrics = ("loss", "loss_recon", "loss_single", "loss_multi", "loss_reg")
        self.val_metrics = tuple(f"val_{metric_name}" for metric_name in self.train_metrics)
        self.label_width = max(len(metric_name) for metric_name in self.train_metrics + self.val_metrics)
        self._progbar = None
        self._steps = None

    def on_epoch_begin(self, epoch, logs=None):
        del logs
        self._steps = self.params.get("steps")
        total_epochs = self.params.get("epochs")
        if total_epochs is not None:
            print(f"\nEpoch {epoch + 1}/{total_epochs}")
        else:
            print(f"\nEpoch {epoch + 1}")
        if self._steps is not None:
            self._progbar = tf.keras.utils.Progbar(target=self._steps, verbose=1, unit_name="step")
        else:
            self._progbar = None

    def on_train_batch_end(self, batch, logs=None):
        del logs
        if self._progbar is None or self._steps is None:
            return

        current_step = batch + 1
        if current_step < self._steps:
            self._progbar.update(current_step)

    def on_epoch_end(self, epoch, logs=None):
        del epoch
        logs = logs or {}

        if self._progbar is not None and self._steps is not None:
            self._progbar.update(self._steps)

        train_line = _build_metric_line(logs, self.train_metrics, self.label_width)
        val_line = _build_metric_line(logs, self.val_metrics, self.label_width)

        if train_line:
            print(train_line)
        if val_line:
            print(val_line)


def stack_data(xdatain, udatain, **kwargs):
    """Parte trayectorias largas en ventanas cortas para entrenamiento."""

    # Dimensiones base: (muestra, tiempo, estado/entrada).
    num_shifts = kwargs["num_shifts"]
    len_time = kwargs["len_time"]

    take_horizon = int(num_shifts * len_time)

    xdata = xdatain[:, :take_horizon, :]
    udata = udatain[:, :take_horizon, :]

    if isinstance(xdata, np.ndarray):
        xdata = np.reshape(xdata, (-1, xdata.shape[2]))
        udata = np.reshape(udata, (-1, udata.shape[2]))

        outX1 = np.reshape(xdata, (-1, len_time, xdata.shape[1]))
        outU1 = np.reshape(udata, (-1, len_time, udata.shape[1]))
    else:
        xdata = tf.reshape(xdata, (-1, xdata.shape[2]))
        udata = tf.reshape(udata, (-1, udata.shape[2]))

        outX1 = tf.reshape(xdata, (-1, len_time, xdata.shape[1]))
        outU1 = tf.reshape(udata, (-1, len_time, udata.shape[1]))

    return outX1, outU1


def scale_data(dataX_raw, dataU_raw, scale=(False, False)):
    scalerX = MinMaxScaler(feature_range=(0.0, 1.0))
    scalerU = MinMaxScaler(feature_range=(0.0, 1.0))

    # Escala estados.
    if scale[0]:
        dataX_resh = np.reshape(dataX_raw, (dataX_raw.shape[0] * dataX_raw.shape[1], dataX_raw.shape[2]))
        scalerX.fit(dataX_resh)

        # Verifica que el reshape preserve los datos originales.
        if np.count_nonzero(np.reshape(dataX_resh, dataX_raw.shape) - dataX_raw) != 0:
            raise RuntimeError("El reshape de estados no preservo los datos originales.")

        # Aplica el escalado.
        dataX = np.reshape(scalerX.transform(dataX_resh), dataX_raw.shape)
    else:
        dataX = dataX_raw

    # Escala entradas.
    if scale[1]:
        dataU_resh = np.reshape(dataU_raw, (dataU_raw.shape[0] * dataU_raw.shape[1], dataU_raw.shape[2]))
        scalerU.fit(dataU_resh)

        # Verifica que el reshape preserve los datos originales.
        if np.count_nonzero(np.reshape(dataU_resh, dataU_raw.shape) - dataU_raw) != 0:
            raise RuntimeError("El reshape de entradas no preservo los datos originales.")

        dataU = np.reshape(scalerU.transform(dataU_resh), dataU_raw.shape)
    else:
        dataU = dataU_raw

    return dataX, dataU, (scalerX, scalerU)


def create_datasets(dataX_scaled, dataU_scaled, opts):
    """Construye datasets de entrenamiento, validacion y prueba."""
    if dataX_scaled.shape[0] != dataU_scaled.shape[0]:
        raise ValueError(
            "dataX_scaled y dataU_scaled deben tener el mismo numero de trayectorias. "
            f"Recibidos: {dataX_scaled.shape}, {dataU_scaled.shape}"
        )
    if dataX_scaled.shape[1] != dataU_scaled.shape[1]:
        raise ValueError(
            "dataX_scaled y dataU_scaled deben tener la misma longitud temporal. "
            f"Recibidos: {dataX_scaled.shape}, {dataU_scaled.shape}"
        )

    dataX, dataU = stack_data(
        dataX_scaled,
        dataU_scaled,
        num_shifts=opts["num_shifts"],
        len_time=opts["len_time"],
    )

    dataX = np.asarray(dataX, dtype=np_dtype_f)
    dataU = np.asarray(dataU, dtype=np_dtype_f)

    batch_size = int(opts["batch_size"])
    seed = _normalize_seed(opts.get("seed"))
    num_samples = int(dataX.shape[0])
    num_batches = num_samples // batch_size
    effective_samples = num_batches * batch_size

    if num_batches < 1:
        raise ValueError(
            "No hay batches completos para entrenamiento. "
            f"Reduce batch_size={opts['batch_size']} o genera mas datos."
        )

    # Se recorta al multiplo exacto de batch_size para que train/val/test queden
    # disjuntos y cada split conserve solo batches completos.
    dataX = dataX[:effective_samples]
    dataU = dataU[:effective_samples]

    # Mezcla una sola vez a nivel de ventana para construir un split mas representativo.
    permutation = np.random.permutation(effective_samples)
    dataX = dataX[permutation]
    dataU = dataU[permutation]

    cache_enabled = bool(opts.get("cache_dataset", False))

    train_size = int((1 - opts["split_val"] - opts["split_test"]) * num_batches)
    val_size = int(opts["split_val"] * num_batches)

    # Siempre reserva al menos un batch para entrenamiento.
    if train_size == 0:
        train_size = 1

    # Reserva al menos un batch de validacion cuando sea posible.
    if opts["split_val"] > 0 and num_batches - train_size >= 1 and val_size == 0:
        val_size = 1

    # Ajusta para no asignar mas batches de los disponibles.
    if train_size + val_size > num_batches:
        val_size = max(0, num_batches - train_size)

    shuffle_buffer_fraction = _normalize_shuffle_fraction(opts.get("shuffle_buffer_fraction", 1.0))
    shuffle_buffer_batches = _estimate_shuffle_buffer_batches(train_size, shuffle_buffer_fraction)
    shuffle_buffer_samples = min(train_size * batch_size, shuffle_buffer_batches * batch_size)

    train_stop = train_size * batch_size
    val_stop = train_stop + val_size * batch_size

    train_ds = _build_split_dataset(
        dataX[:train_stop],
        dataU[:train_stop],
        batch_size=batch_size,
        cache_enabled=cache_enabled,
        shuffle_buffer_samples=shuffle_buffer_samples,
        shuffle_seed=seed,
    )
    val_ds = _build_split_dataset(
        dataX[train_stop:val_stop],
        dataU[train_stop:val_stop],
        batch_size=batch_size,
        cache_enabled=cache_enabled,
    )
    test_ds = _build_split_dataset(
        dataX[val_stop:],
        dataU[val_stop:],
        batch_size=batch_size,
        cache_enabled=cache_enabled,
    )

    _log_dataset_summary(
        num_samples=effective_samples,
        num_batches=num_batches,
        train_batches=train_size,
        val_batches=val_size,
        test_batches=num_batches - train_size - val_size,
        opts=opts,
        shuffle_buffer_fraction=shuffle_buffer_fraction,
        shuffle_buffer_batches=shuffle_buffer_batches,
        cache_enabled=cache_enabled,
    )

    return train_ds, val_ds, test_ds


def run_example(opts, dataX_raw, dataU_raw, *, summary_rows: list[CheckpointRow] | None = None):
    opts = dict(opts)
    _validate_training_options(opts, dataX_raw, dataU_raw)
    _set_global_seed(opts.get("seed"))

    dataX_scaled, dataU_scaled, (scalerX, scalerU) = scale_data(dataX_raw, dataU_raw, scale=opts["scale"])

    if dataX_scaled.shape[-1] != opts["n_x"]:
        raise ValueError(
            f"dataX_scaled tiene {dataX_scaled.shape[-1]} estados, pero opts['n_x']={opts['n_x']}"
        )
    if dataU_scaled.shape[-1] != opts["n_u"]:
        raise ValueError(
            f"dataU_scaled tiene {dataU_scaled.shape[-1]} entradas, pero opts['n_u']={opts['n_u']}"
        )

    # Construye el modelo Koopman.
    koopman = KoopmanModel(opts)

    # Actualiza opciones derivadas del modelo y los datos.
    opts["len_time"] = koopman.len_time
    opts["num_shifts"] = int(np.floor(dataX_scaled.shape[1] / koopman.len_time))

    raw_trajectories = int(dataX_raw.shape[0])
    raw_time_steps = int(dataX_raw.shape[1])
    raw_windows = int(raw_trajectories * opts["num_shifts"])
    num_trainable_parameters = int(np.asarray(koopman.num_trainable_variables).reshape(-1)[0])

    train_ds, val_ds, test_ds = create_datasets(dataX_scaled, dataU_scaled, opts)
    effective_windows = int((len(train_ds) + len(val_ds) + len(test_ds)) * opts["batch_size"])
    dropped_windows = int(raw_windows - effective_windows)

    # Configura el optimizador y el callback de checkpoints.
    opt = tf.keras.optimizers.Adam(learning_rate=opts["lr"])

    run_id = datetime.datetime.now().strftime("%m%d_%H%M%S")
    checkpoint_filepath = get_checkpoint_path(f"ckpt_{run_id}_ep{{epoch:03d}}.weights.h5")
    best_history_path = _build_best_val_loss_history_path(run_id)
    dual_check_point = DualBestCheckpoint(
        filepath_pattern=checkpoint_filepath,
        keep_top_k=int(opts.get("keep_top_k", 1)),
        scalerX=scalerX if opts["scale"][0] else None,
        scalerU=scalerU if opts["scale"][1] else None,
        opts=opts,
        best_history_path=best_history_path,
    )
    aligned_epoch_logger = AlignedEpochLogger()
    lr_scheduler = _build_lr_scheduler(opts)
    callbacks = [dual_check_point, aligned_epoch_logger]
    if lr_scheduler is not None:
        callbacks.insert(0, lr_scheduler)

    print("\n\nTrain Koopman-Wiener")

    koopman.ssm.trainable = True
    koopman.encoder.trainable = True
    koopman.decoder.trainable = True

    koopman.compile(optimizer=opt)
    koopman.run_eagerly = False
    # Construye el modelo antes de empezar a guardar checkpoints.
    koopman.build((None, opts["n_x"] + opts["n_u"]))

    validation_data = val_ds if len(val_ds) > 0 else None

    train_start_time = time.perf_counter()
    history = koopman.fit(
        x=train_ds,
        epochs=opts["epochs"],
        validation_data=validation_data,
        callbacks=callbacks,
        verbose=0,
    )
    training_duration_s = time.perf_counter() - train_start_time

    best_checkpoint_path = dual_check_point.last_saved_path
    log_path = _build_training_log_path(best_checkpoint_path, run_id)
    summary_lines = _build_run_summary_lines(
        opts=opts,
        run_id=run_id,
        raw_trajectories=raw_trajectories,
        raw_time_steps=raw_time_steps,
        raw_windows=raw_windows,
        effective_windows=effective_windows,
        dropped_windows=dropped_windows,
        train_batches=len(train_ds),
        val_batches=len(val_ds),
        test_batches=len(test_ds),
        num_trainable_parameters=num_trainable_parameters,
        training_duration_s=training_duration_s,
    )
    summary_lines.extend(_build_artifact_summary_lines(best_checkpoint_path, log_path, best_history_path))
    _append_best_epoch_summary(summary_lines, history.history, aligned_epoch_logger)

    summary_text = "\n".join(summary_lines) + "\n"
    with open(log_path, "w") as handle:
        handle.write(summary_text)

    architecture = tuple(int(layer["nodes"]) for layer in opts["encoder"]["layers"])
    checkpoint_row = (best_checkpoint_path, int(opts["n_z"]), architecture)
    if summary_rows is None:
        print_checkpoint_summary("Training Summary", [checkpoint_row], REPO_ROOT)
    else:
        summary_rows.append(checkpoint_row)
    return log_path


def get_checkpoint_path(name):
    ckpt_dir = Path(__file__).resolve().parents[1] / CKPT_DIRNAME
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return str(ckpt_dir / name)
