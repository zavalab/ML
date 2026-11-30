from __future__ import annotations

import os


def configure_tensorflow_env() -> None:
    """Fija banderas de entorno antes de importar TensorFlow."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


configure_tensorflow_env()
