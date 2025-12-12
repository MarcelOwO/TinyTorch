import numpy as np
from core.activations import TOLERANCE
from tensor import Tensor

from typing import Optional

TOLERANCE = 1e-10


class Sigmoid:
    def forward(self, t: Tensor) -> Tensor:
        return Tensor(1 / (1 + np.exp(-t.data)))

    def __call__(self, t: Tensor) -> Tensor:
        return self.forward(t)

    # def backward(self, grad: Tensor) -> Tensor:
    #    pass


class ReLU:
    def forward(self, t: Tensor) -> Tensor:
        return Tensor(np.maximum(0, t.data))

    def __call__(self, t: Tensor) -> Tensor:
        return self.forward(t)

    # def backward(self, grad: Tensor) -> Tensor:
    #    pass


class Tanh:
    def forward(self, t: Tensor) -> Tensor:
        return Tensor(np.tanh(t.data))

    def __call__(self, t: Tensor) -> Tensor:
        return self.forward(t)

    # def backward(self, grad: Tensor) -> Tensor:
    #    pass


class GELU:
    def forward(self, t: Tensor) -> Tensor:
        return Tensor(t.data * (1 / (1 + np.exp(-1.702 * t.data))))

    def __call__(self, t: Tensor) -> Tensor:
        return self.forward(t)

    # def backward(self, grad: Tensor) -> Tensor:
    #    pass


class Softmax:
    def forward(self, t: Tensor, dim: int = -1) -> Tensor:
        exp = np.exp(t.data - np.max(t.data, axis=dim, keepdims=True))
        sum = np.sum(exp, axis=dim, keepdims=True)
        div = np.divide(exp, sum)
        return Tensor(div)

    def __call__(self, t: Tensor, dim: int = -1) -> Tensor:
        return self.forward(t, dim)

    # def backward(self, grad: Tensor) -> Tensor:
    #    pass
