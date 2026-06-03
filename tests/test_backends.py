from __future__ import annotations

import numpy as np
import pytest

from calcium_flim_imager import backends
from calcium_flim_imager.backends import resolve_backend, to_numpy


def test_auto_backend_defaults_to_numpy() -> None:
    backend = resolve_backend("auto")

    assert backend.name == "numpy"
    assert backend.module is np


def test_cupy_backend_falls_back_to_numpy_when_unavailable(monkeypatch) -> None:
    messages: list[str] = []

    def raise_import_error():
        raise ImportError("no cupy here")

    monkeypatch.setattr(backends, "_import_cupy", raise_import_error)

    backend = resolve_backend("cupy", warn=messages.append)

    assert backend.name == "numpy"
    assert "Falling back to NumPy" in messages[0]


def test_to_numpy_returns_numpy_array_for_numpy_backend() -> None:
    backend = resolve_backend("numpy")
    array = np.array([1, 2, 3])

    result = to_numpy(array, backend)

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, array)


def test_resolve_backend_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported backend"):
        resolve_backend("not-a-backend")
