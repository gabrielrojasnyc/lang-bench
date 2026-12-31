"""Wrappers around the two C bridges. NumPy arrays are passed as pointers, without copying."""

import ctypes
from pathlib import Path

import numpy as np

BRIDGE = Path(__file__).resolve().parents[2] / "bridge/build"
Floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
Tokens = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")


class _Engine:
    def __init__(self, name: str):
        self._name = name
        self._library = ctypes.CDLL(str(BRIDGE / f"lib{name}.so"))
        self._error = self._function("error", ctypes.c_char_p)

    def _function(self, name: str, result, *arguments):
        function = self._library[f"{self._name}_{name}"]
        function.restype = result
        function.argtypes = arguments
        return function

    def _checked(self, value):
        """Every bridge call reports failure as a null handle or a negative time."""
        if value is None or value < 0:
            raise RuntimeError(self._error().decode())
        return value


class Detector(_Engine):
    def __init__(self, model_path: str):
        super().__init__("detector")
        self._run = self._function("run", ctypes.c_int64, ctypes.c_void_p, Floats, Floats)
        self._handle = self._checked(self._function("open", ctypes.c_void_p, ctypes.c_char_p)(model_path.encode()))

    def run(self, pixels: np.ndarray, predictions: np.ndarray) -> int:
        """Returns the nanoseconds spent inside the engine."""
        return self._checked(self._run(self._handle, pixels, predictions))


class Generator(_Engine):
    def __init__(self, model_path: str, max_tokens: int):
        super().__init__("generator")
        self._prompt = self._function("prompt", ctypes.c_int64, ctypes.c_void_p, Tokens, ctypes.c_int32, Floats)
        self._next = self._function("next", ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, Floats)
        open_ = self._function("open", ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32)
        self._handle = self._checked(open_(model_path.encode(), max_tokens))
        self.vocabulary = self._function("vocabulary", ctypes.c_int32, ctypes.c_void_p)(self._handle)

    def prompt(self, tokens: np.ndarray, scores: np.ndarray) -> int:
        """Returns the nanoseconds spent inside the engine."""
        return self._checked(self._prompt(self._handle, tokens, len(tokens), scores))

    def next(self, token: int, scores: np.ndarray) -> int:
        """Returns the nanoseconds spent inside the engine."""
        return self._checked(self._next(self._handle, token, scores))
