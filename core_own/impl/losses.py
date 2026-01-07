import numpy as np
from typing import Optional

from .tensor import Tensor
from .activations import ReLU
from .layers import Linear

EPSILON = 1e-7


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:

    max_vals = np.max(x.data, axis=dim, keepdims=True)

    shifted = x.data - max_vals

    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))

    result = x.data - max_vals - log_sum_exp

    return Tensor(result)


class MSELoss:

    def __init__(self):

        pass

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:

        diff = predictions.data - targets.data

        squared_diff = diff**2

        mse = np.mean(squared_diff)

        return Tensor(mse)

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:

        return self.forward(predictions, targets)

    def backward(self) -> Tensor:

        pass


class CrossEntropyLoss:

    def __init__(self):

        pass

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:

        log_probs = log_softmax(logits, dim=-1)

        batch_size = logits.shape[0]
        target_indices = targets.data.astype(int)

        selected_log_probs = log_probs.data[np.arange(batch_size), target_indices]

        cross_entropy = -np.mean(selected_log_probs)

        return Tensor(cross_entropy)

    def __call__(self, logits: Tensor, targets: Tensor) -> Tensor:

        return self.forward(logits, targets)

    def backward(self) -> Tensor:

        pass


class BinaryCrossEntropyLoss:

    def __init__(self):

        pass

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:

        eps = EPSILON
        clamped_preds = np.clip(predictions.data, eps, 1 - eps)

        log_preds = np.log(clamped_preds)
        log_one_minus_preds = np.log(1 - clamped_preds)

        bce_per_sample = -(
            targets.data * log_preds + (1 - targets.data) * log_one_minus_preds
        )

        bce_loss = np.mean(bce_per_sample)

        return Tensor(bce_loss)

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:

        return self.forward(predictions, targets)

    def backward(self) -> Tensor:

        pass
