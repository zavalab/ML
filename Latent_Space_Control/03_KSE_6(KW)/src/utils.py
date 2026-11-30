from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path

CKPT_DIRNAME = "ckpt"

TRAINING_METRIC_COLUMNS = (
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


def _checkpoint_base_name(checkpoint_path: str | Path) -> str:
    """Devuelve el nombre base de un checkpoint sin sufijos de pesos."""
    ckpt = Path(checkpoint_path)
    if ckpt.name.endswith(".weights.h5"):
        return ckpt.name[:-len(".weights.h5")]
    return ckpt.stem


def get_scalers_path(checkpoint_path: str | Path) -> Path:
    """Devuelve la ruta del archivo de scalers asociado a un checkpoint."""
    ckpt = Path(checkpoint_path)
    base_name = _checkpoint_base_name(ckpt)
    return ckpt.with_name(f"{base_name}.scalers.npz")


def get_options_path(checkpoint_path: str | Path) -> Path:
    """Devuelve la ruta del archivo de opciones asociado a un checkpoint."""
    ckpt = Path(checkpoint_path)
    base_name = _checkpoint_base_name(ckpt)
    return ckpt.with_name(f"{base_name}.opts.json")


def _to_jsonable(value):
    """Convierte estructuras de Python/Numpy a un formato serializable en JSON."""
    import numpy as np

    if isinstance(value, dict):
        return {str(key): _to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _build_minmax_scaler_from_params(scale_values, min_values):
    """Reconstruye un ``MinMaxScaler`` a partir de sus parametros afines."""
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.scale_ = scale_values
    scaler.min_ = min_values
    scaler.data_min_ = -min_values / scale_values
    scaler.data_max_ = (1.0 - min_values) / scale_values
    scaler.data_range_ = scaler.data_max_ - scaler.data_min_
    scaler.n_features_in_ = scale_values.shape[0]
    scaler.n_samples_seen_ = 0
    return scaler


def save_scalers(checkpoint_path: str | Path, scalerX, scalerU) -> Path:
    """Guarda los parametros de ``scalerX`` y ``scalerU`` junto al checkpoint."""
    import numpy as np

    scalers_path = get_scalers_path(checkpoint_path)
    payload = {
        "has_scalerX": scalerX is not None,
        "has_scalerU": scalerU is not None,
    }
    if scalerX is not None:
        payload["scalerX_scale"] = scalerX.scale_.astype(np.float64)
        payload["scalerX_min"] = scalerX.min_.astype(np.float64)
    if scalerU is not None:
        payload["scalerU_scale"] = scalerU.scale_.astype(np.float64)
        payload["scalerU_min"] = scalerU.min_.astype(np.float64)

    np.savez(scalers_path, **payload)
    return scalers_path


def save_options(checkpoint_path: str | Path, opts: dict) -> Path:
    """Guarda las opciones del entrenamiento junto al checkpoint."""
    options_path = get_options_path(checkpoint_path)
    with open(options_path, "w", encoding="utf-8") as handle:
        json.dump(_to_jsonable(opts), handle, indent=2, sort_keys=True)
    return options_path


def load_scalers(checkpoint_path: str | Path):
    """Carga ``scalerX`` y ``scalerU`` desde el archivo hermano del checkpoint."""
    import numpy as np

    scalers_path = get_scalers_path(checkpoint_path)
    if not scalers_path.exists():
        raise FileNotFoundError(f"No existe el archivo de scalers asociado: {scalers_path}")

    with np.load(scalers_path, allow_pickle=False) as payload:
        scalerX = None
        scalerU = None
        if bool(payload["has_scalerX"]):
            scalerX = _build_minmax_scaler_from_params(payload["scalerX_scale"], payload["scalerX_min"])
        if bool(payload["has_scalerU"]):
            scalerU = _build_minmax_scaler_from_params(payload["scalerU_scale"], payload["scalerU_min"])
    return scalerX, scalerU, scalers_path


def load_options(checkpoint_path: str | Path):
    """Carga las opciones del entrenamiento desde el archivo hermano del checkpoint."""
    options_path = get_options_path(checkpoint_path)
    if not options_path.exists():
        raise FileNotFoundError(f"No existe el archivo de opciones asociado: {options_path}")

    with open(options_path, "r", encoding="utf-8") as handle:
        opts = json.load(handle)
    return opts, options_path


def load_trajectory_data(hdf5_path: str | Path):
    """Carga trayectorias almacenadas como ``scenario_i/{x_t,u_t}``.

    Los datasets se guardan con forma ``(variable, tiempo)``. Esta funcion
    devuelve estados y controles con forma ``(trayectoria, tiempo, variable)``
    y elimina la primera fila de ``u_t``, reservada para la malla temporal.
    """
    import h5py
    import numpy as np

    hdf5_path = Path(hdf5_path)
    dataX = []
    dataU = []

    with h5py.File(hdf5_path, "r") as hf:
        scenario_names = sorted(hf.keys())
        if not scenario_names:
            raise ValueError(f"El archivo HDF5 no contiene escenarios: {hdf5_path}")

        for scenario_name in scenario_names:
            scenario_group = hf[scenario_name]
            if not isinstance(scenario_group, h5py.Group):
                raise ValueError(
                    "Formato HDF5 no soportado. Se esperaba una jerarquia "
                    "tipo scenario_i/{x_t,u_t}."
                )
            if "x_t" not in scenario_group or "u_t" not in scenario_group:
                raise ValueError(
                    f"Formato HDF5 no soportado. {scenario_name} debe contener "
                    "directamente 'x_t' y 'u_t'."
                )

            x_t = np.asarray(scenario_group["x_t"][:])
            u_t = np.asarray(scenario_group["u_t"][:])
            if x_t.ndim != 2 or u_t.ndim != 2:
                raise ValueError(
                    f"{scenario_name}: x_t y u_t deben ser arreglos 2D. "
                    f"Recibidos: x_t{x_t.shape}, u_t{u_t.shape}"
                )
            if x_t.shape[1] != u_t.shape[1]:
                raise ValueError(
                    f"{scenario_name}: x_t y u_t deben tener la misma longitud temporal."
                )
            if u_t.shape[0] < 2:
                raise ValueError(
                    f"{scenario_name}: u_t debe contener tiempo y al menos una entrada."
                )

            dataX.append(np.swapaxes(x_t, 0, 1))
            dataU.append(np.swapaxes(u_t[1:, :], 0, 1))

    try:
        return np.stack(dataX, axis=0), np.stack(dataU, axis=0)
    except ValueError as exc:
        raise ValueError(
            "Todas las trayectorias deben tener las mismas dimensiones y longitud temporal."
        ) from exc


def read_training_summary(log_path: str | Path | None):
    """Extrae las metricas de la mejor epoca desde un log de entrenamiento."""
    import re

    metrics = {metric_name: float("nan") for metric_name in TRAINING_METRIC_COLUMNS}
    if log_path is None:
        return metrics

    log_path = Path(log_path)
    if not log_path.exists():
        return metrics

    metric_pattern = re.compile(
        r"([A-Za-z0-9_]+)\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    )
    with open(log_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            for metric_name, metric_value in metric_pattern.findall(raw_line):
                if metric_name in metrics:
                    metrics[metric_name] = float(metric_value)

    return metrics


def append_sweep_row(csv_path: str | Path, n_z, n, metrics: dict) -> None:
    """Agrega al CSV de sweep una arquitectura y sus metricas de entrenamiento."""
    import csv

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    canonical_columns = ("n_z", "n", *TRAINING_METRIC_COLUMNS)
    row = {
        "n_z": int(n_z),
        "n": ",".join(map(str, n)),
        **{metric_name: metrics[metric_name] for metric_name in TRAINING_METRIC_COLUMNS},
    }

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header:
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            existing_header = next(csv.reader(handle), None)
        if tuple(existing_header or ()) != canonical_columns:
            raise ValueError(
                f"Encabezado incompatible en {csv_path}. "
                f"Esperado: {canonical_columns}; recibido: {tuple(existing_header or ())}"
            )

    with open(csv_path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=canonical_columns)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def choose_checkpoint(repo_root: Path, checkpoint: str | Path | None = None) -> Path:
    """Devuelve el checkpoint a usar para el ROM.

    Si ``checkpoint`` viene definido, lo resuelve respecto a ``repo_root`` cuando
    se pasa como ruta relativa. Si no se define, busca automaticamente el archivo
    ``*.weights.h5`` mas reciente dentro de ``repo_root / "ckpt"``.
    """
    if checkpoint:
        ckpt = Path(checkpoint).expanduser()
        if not ckpt.is_absolute():
            ckpt = repo_root / ckpt
        if not ckpt.exists():
            raise FileNotFoundError(f"No existe el checkpoint especificado: {ckpt}")
        return ckpt

    ckpt_dir = repo_root / CKPT_DIRNAME
    cands = sorted(ckpt_dir.glob("*.weights.h5"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No se encontraron checkpoints en {ckpt_dir}")
    return cands[0]


def load_rom(
    repo_root: Path,
    create_example_fn=None,
    checkpoint: str | Path | None = None,
    return_raw_data: bool = False,
):
    """Reconstruye el modelo ROM entrenado junto con su configuracion.

    Flujo interno:
    1. Carga ``opts`` desde el archivo hermano del checkpoint cuando existe.
    2. Carga los escaladores desde el archivo hermano del checkpoint cuando existen.
    3. Si falta alguno de esos artefactos y se provee ``create_example_fn``,
       lo usa como fallback para reconstruir configuracion y datos base.
    4. Instancia ``KoopmanModel`` y carga el checkpoint seleccionado.

    Retorna ``(model, opts, scalerX, scalerU, ckpt)``.
    Si ``return_raw_data`` es ``True``, agrega ``dataX_raw`` y ``dataU_raw`` al final.
    """
    from src.tf_runtime import configure_tensorflow_env

    configure_tensorflow_env()
    import tensorflow as tf

    from src.model import KoopmanModel, dtype_f

    ckpt = choose_checkpoint(repo_root, checkpoint)
    dataX_raw = None
    dataU_raw = None

    try:
        opts, _ = load_options(ckpt)
    except FileNotFoundError:
        if create_example_fn is None:
            raise FileNotFoundError(
                f"No existe el archivo de opciones asociado: {get_options_path(ckpt)}"
            )
        opts, dataX_raw, dataU_raw = create_example_fn()

    try:
        scalerX, scalerU, _ = load_scalers(ckpt)
    except FileNotFoundError:
        if create_example_fn is None:
            raise FileNotFoundError(
                f"No existe el archivo de scalers asociado: {get_scalers_path(ckpt)}"
            )
        if dataX_raw is None or dataU_raw is None:
            _, dataX_raw, dataU_raw = create_example_fn()
        from src.training import scale_data

        _, _, (scalerX, scalerU) = scale_data(dataX_raw, dataU_raw, scale=opts["scale"])

    model = KoopmanModel(opts)
    # Fuerza la construccion del modelo antes de cargar pesos.
    _ = model(tf.zeros((1, opts["n_x"] + opts["n_u"]), dtype=dtype_f))
    model.load_weights(str(ckpt))

    result = (model, opts, scalerX, scalerU, ckpt)
    if return_raw_data:
        if dataX_raw is None or dataU_raw is None:
            if create_example_fn is None:
                raise ValueError(
                    "return_raw_data=True requiere create_example_fn cuando no se cargaron datos base."
                )
            _, dataX_raw, dataU_raw = create_example_fn()
        return result + (dataX_raw, dataU_raw)
    return result


def rollout_model(model, x0_scaled, u_scaled):
    """Rollout libre del ROM: z(k+1)=f(z(k),u(k)), x(k)=decoder(z(k))."""
    import numpy as np

    from src.tf_runtime import configure_tensorflow_env

    configure_tensorflow_env()
    import tensorflow as tf

    from src.model import dtype_f

    x0_tf = tf.constant(x0_scaled, dtype=dtype_f)
    u_tf = tf.constant(u_scaled, dtype=dtype_f)

    z0 = model.encoder(x0_tf)
    x0_rec = model.decoder(z0)

    z_hist = [z0.numpy().reshape(-1)]
    x_hist = [x0_rec.numpy().reshape(-1)]

    z_k = z0
    for k in range(u_tf.shape[0]):
        u_k = u_tf[k : k + 1, :]
        z_k = model.ssm((z_k, u_k))
        x_k = model.decoder(z_k)

        z_hist.append(z_k.numpy().reshape(-1))
        x_hist.append(x_k.numpy().reshape(-1))

    return np.vstack(x_hist), np.vstack(z_hist)


def scale_state_input(x_phys, u_phys, opts: dict, scalerX, scalerU):
    """Escala estado y control al espacio del modelo cuando aplica.

    ``x_phys`` y ``u_phys`` se interpretan en unidades fisicas. La funcion revisa
    ``opts["scale"]`` para decidir si debe pasar por ``scalerX`` y ``scalerU``.
    Siempre devuelve copias ``numpy`` en ``float64`` para evitar modificar los
    arreglos originales del llamador.
    """
    import numpy as np

    scale_x, scale_u = opts["scale"]

    x_model = np.asarray(x_phys, dtype=np.float64).copy()
    u_model = np.asarray(u_phys, dtype=np.float64).copy()

    if scale_x and scalerX is not None:
        x_model = scalerX.transform(x_model)

    if scale_u and scalerU is not None:
        u_model = scalerU.transform(u_model)

    return x_model, u_model


def get_scaler_affine(dim: int, scaler):
    """Devuelve la forma afin ``y = scale * x + offset`` de un scaler.

    Para los ``MinMaxScaler`` usados en el proyecto, esto permite escribir la
    transformacion sin llamar directamente a ``transform`` dentro de expresiones
    vectorizadas o codigo de optimizacion. Si ``scaler`` es ``None``, retorna la
    transformacion identidad del tamano pedido.
    """
    import numpy as np

    if scaler is None:
        return np.ones(dim, dtype=np.float64), np.zeros(dim, dtype=np.float64)
    return scaler.scale_.astype(np.float64), scaler.min_.astype(np.float64)


def compute_num_steps(t_final: float, dt: float) -> int:
    """Convierte ``T_FINAL`` y ``DT`` al numero entero de pasos del horizonte.

    La funcion exige que ``t_final / dt`` sea esencialmente entero para evitar
    desajustes silenciosos entre el tiempo total definido por el usuario y la
    cantidad real de pasos usada por las simulaciones u optimizaciones.
    """
    import numpy as np

    if dt <= 0.0:
        raise ValueError("DT debe ser positivo.")
    if t_final <= 0.0:
        raise ValueError("T_FINAL debe ser positivo.")

    n_steps_float = float(t_final) / float(dt)
    n_steps = int(round(n_steps_float))
    if not np.isclose(n_steps_float, n_steps, rtol=0.0, atol=1e-10):
        raise ValueError(f"T_FINAL / DT debe ser entero. Recibido: {n_steps_float}")
    if n_steps < 1:
        raise ValueError("El horizonte debe tener al menos un paso.")
    return n_steps


def format_repo_path(path_value, repo_root: Path) -> str:
    """Formatea una ruta relativa al repo cuando sea posible."""
    path_obj = Path(path_value)
    try:
        return str(path_obj.relative_to(repo_root))
    except ValueError:
        return str(path_obj)


def print_info_block(title: str, rows) -> None:
    """Imprime informacion en un bloque simple y consistente."""
    print("")
    print(title)
    print("=" * len(title))
    for label, value in rows:
        print(f"{label}: {value}")


CheckpointRow = tuple[str | Path | None, int | None, tuple[int, ...] | None]


def print_checkpoint_summary(title: str, rows: Iterable[CheckpointRow], repo_root: Path) -> None:
    """Print one console row for each checkpoint used or produced."""
    columns = ("Checkpoint", "n_z", "Architecture")
    entries = [
        (
            format_repo_path(checkpoint, repo_root) if checkpoint else "Unavailable",
            str(n_z) if n_z is not None else "Unavailable",
            str(architecture) if architecture is not None else "Unavailable",
        )
        for checkpoint, n_z, architecture in rows
    ]
    if not entries:
        return

    checkpoint_width = max(len(value) for value, _, _ in [columns, *entries])
    latent_width = max(len(value) for _, value, _ in [columns, *entries])
    print()
    print(title)
    print("=" * len(title))
    for checkpoint, n_z, architecture in [columns, *entries]:
        print(f"{checkpoint:<{checkpoint_width}}  {n_z:>{latent_width}}  {architecture}")


def saved_checkpoint_row(payload, repo_root: Path, n_z: int | None) -> CheckpointRow:
    """Recover the model metadata from an OCP solution and its checkpoint options."""
    if n_z is None and "n_z" in payload:
        n_z = int(payload["n_z"].item())
    architecture = (
        tuple(int(nodes) for nodes in payload["encoder_nodes"])
        if "encoder_nodes" in payload else None
    )
    checkpoint = payload["checkpoint_used"].item() if "checkpoint_used" in payload else None
    if not checkpoint:
        return None, n_z, architecture
    if isinstance(checkpoint, bytes):
        checkpoint = checkpoint.decode("utf-8", errors="replace")

    checkpoint_path = repo_root / Path(checkpoint).expanduser()
    local_path = repo_root / CKPT_DIRNAME / checkpoint_path.name
    # A saved solution may refer to a checkpoint from an earlier project location.
    if get_options_path(local_path).is_file() and not get_options_path(checkpoint_path).is_file():
        checkpoint_path = local_path
    if (architecture is None or n_z is None) and get_options_path(checkpoint_path).is_file():
        opts, _ = load_options(checkpoint_path)
        layers = opts.get("encoder", {}).get("layers")
        if architecture is None and layers is not None:
            architecture = tuple(int(layer["nodes"]) for layer in layers)
        if n_z is None and "n_z" in opts:
            n_z = int(opts["n_z"])
    return checkpoint_path, n_z, architecture
