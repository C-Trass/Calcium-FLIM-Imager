"""Optional numerical backend selection."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from typing import Callable, Any

import numpy as np

BACKEND_ENV_VAR = "CALCIUM_FLIM_IMAGER_BACKEND"
BACKEND_OPTIONS = ("auto", "numpy", "cupy")


@dataclass(frozen=True)
class ArrayBackend:
    """Resolved array backend for numerical operations."""

    name: str
    module: Any
    requested: str
    warning: str | None = None

    @property
    def is_gpu(self) -> bool:
        return self.name == "cupy"


def resolve_backend(
    requested: str | None = None,
    *,
    warn: Callable[[str], None] | None = None,
) -> ArrayBackend:
    """Resolve an optional array backend.

    ``auto`` currently resolves to NumPy to keep the default backend stable.
    CuPy is used only when explicitly requested and importable.
    """
    requested_name = (requested or os.environ.get(BACKEND_ENV_VAR, "auto")).lower()
    if requested_name not in BACKEND_OPTIONS:
        raise ValueError(f"Unsupported backend '{requested_name}'. Supported backends: {', '.join(BACKEND_OPTIONS)}")

    if requested_name in {"auto", "numpy"}:
        return ArrayBackend(name="numpy", module=np, requested=requested_name)

    try:
        cupy = _import_cupy()
    except Exception as exc:
        message = f"CuPy backend requested but unavailable ({exc}). Falling back to NumPy."
        if warn is not None:
            warn(message)
        return ArrayBackend(name="numpy", module=np, requested=requested_name, warning=message)

    return ArrayBackend(name="cupy", module=cupy, requested=requested_name)


def to_numpy(array, backend: ArrayBackend | None = None):
    """Return a CPU NumPy array from a backend array."""
    if backend is not None and backend.name == "cupy":
        return backend.module.asnumpy(array)
    return np.asarray(array)


def _import_cupy():
    return importlib.import_module("cupy")
