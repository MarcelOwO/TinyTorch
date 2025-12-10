from typing import List, Optional, Tuple, Union

import numpy as np


class Tensor:
    def __init__(
        self, data: Union[int, float, List, np.ndarray], dtype: Optional[str] = None
    ):
        self._data: np.ndarray = np.asarray(data, dtype=dtype)

        self._dtype = np._dtype = self._data.dtype

    @property
    def data(self) -> np.ndarray:
        return self._data

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._data.shape

    @property
    def size(self) -> int:
        return self._data.size

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def __repr__(self) -> str:
        return np.array2string(self._data)

    def add(self, other: "Tensor") -> "Tensor":
        return Tensor(np.add(self._data, other._data))

    def multiply(self, other: "Tensor") -> "Tensor":
        return Tensor(np.multiply(self._data, other._data))

    def __add__(self, other: Union["Tensor", int, float]) -> "Tensor":
        if isinstance(other, (int, float)):
            return self + Tensor(other)
        else:
            return self.add(other)

    def __mul__(self, other: Union["Tensor", int, float]) -> "Tensor":
        if isinstance(other, (int, float)):
            return self * Tensor(other)
        else:
            return self.multiply(other)

    def __sub__(self, other: Union["Tensor", int, float]) -> "Tensor":
        if isinstance(other, (int, float)):
            return self - Tensor(other)
        else:
            return Tensor(np.subtract(self._data, other._data))

    def __truediv__(self, other: Union["Tensor", int, float]) -> "Tensor":
        if isinstance(other, (int, float)):
            return self / Tensor(other)
        else:
            return Tensor(np.true_divide(self._data, other._data))

    def mean(self) -> "Tensor":
        return Tensor(np.mean(self.data, dtype=np.float64))

    def matmul(self, other: "Tensor") -> "Tensor":
        return Tensor(np.matmul(self._data, other._data))
