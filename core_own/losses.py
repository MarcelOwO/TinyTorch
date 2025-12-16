import numpy as np
from typing import Optional

from tensor import Tensor
from activations import ReLU
from layers import Linear

EPSILON = 1e-7


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    max = np.max(x.data, axis=dim, keepdims=True)
    shifted = x.data - max
    log_sum_exp = np.log(np.sum(np.exp(shifted)))
    return Tensor(input - max - log_sum_exp)


class MSELoss:
    def __init__(self):
        pass

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        dif = predictions.data - targets.data
        sqre = dif**2
        mse = np.mean(sqre)
        return Tensor(mse)

    def __call__(self, predictions: Tensor, targets: Tensor):
        return self.forward(predictions, targets)

        # def backward(self) -> Tensor:
        # pass


class CrossEntropyLoss:
    def __init__(sefl):
        pass

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        log_probs = log_softmax(logits, dim=-1)

        batch_size = logits.shape[0]

        target_indices = targets.data.astype(int)

        selected_log_probs = log_probs.data[np.arange(batch_size), target_indices]

        cross_entropy = -np.mean(selected_log_probs)

        return Tensor(cross_entropy)

    def __call__(self, logits: Tensor, target: Tensor) -> Tensor:
        return self.forward(logits, target)

    # def backward(self) ->Tensor:
    # pass


class BinaryCrossEntropyLoss:
    def __init__(self):
        pass

    def forward(self, predictions: Tensor, target: Tensor) -> Tensor:
        clamp = np.clip(predictions.data, 1e-7, 1 - 1e-7)
        val = -(target.data * np.log(clamp) + (1 - target.data) * np.log(1 - clamp))
        mean = np.mean(val)
        return Tensor(mean)

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        return self.forward(predictions, targets)

    # backward(self)->Tensor:
    # pass
