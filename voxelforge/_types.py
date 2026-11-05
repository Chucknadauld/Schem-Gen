"""Shared numpy array type aliases."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
I32 = NDArray[np.int32]
I64 = NDArray[np.int64]
U8 = NDArray[np.uint8]
U32 = NDArray[np.uint32]
BoolArray = NDArray[np.bool_]
AnyArray = NDArray[Any]

__all__ = ["F32", "F64", "I32", "I64", "U8", "U32", "AnyArray", "BoolArray"]
