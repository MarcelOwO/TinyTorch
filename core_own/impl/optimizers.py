import sys, os

from numpy.typing import NDArray

sys.path.append(os.path.abspath(".."))

import numpy as np
from typing import List, Union, Optional, Dict, Any

from .tensor import Tensor


DEFAULT_LEARNING_RATE_SGD = 0.01
DEFAULT_LEARNING_RATE_ADAM = 0.001
DEFAULT_MOMENTUM = 0.9
DEFAULT_BETA1 = 0.9
DEFAULT_BETA2 = 0.999
DEFAULT_EPS = 1e-8
DEFAULT_WEIGHT_DECAY_ADAMW = 0.01


class Optimizer:

    def __init__(self, params: List[Tensor]):
        if not isinstance(params, list):
            params = list(params)

        for i, param in enumerate(params):
            if not param.requires_grad:
                raise ValueError(
                    f"Parameter {i} does not require gradients. Set requires_grad=True."
                )

        self.params = params
        self.step_count = 0

    def zero_grad(self):
        for param in self.params:
            param.grad = None

    def step(self):
        raise NotImplementedError("Subclasses must implement step()")


class SGD(Optimizer):

    def __init__(
        self,
        params: List[Tensor],
        lr: float = DEFAULT_LEARNING_RATE_SGD,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ):
        super().__init__(params)

        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.step_count = 0

        self.momentum_buffers = [None for _ in self.params]

    def has_momentum(self) -> bool:

        return self.momentum > 0

    def get_momentum_state(self) -> Optional[List]:

        if not self.has_momentum():
            return None
        return [
            buf.copy() if buf is not None else None for buf in self.momentum_buffers
        ]

    def set_momentum_state(self, state: Optional[List]) -> None:

        if state is None or not self.has_momentum():
            return

        if len(state) != len(self.momentum_buffers):
            raise ValueError(
                f"State length {len(state)} doesn't match "
                f"optimizer parameters {len(self.momentum_buffers)}"
            )

        for i, buf in enumerate(state):
            if buf is not None:
                self.momentum_buffers[i] = buf.copy()

    def step(self):

        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            grad = param.grad

            if isinstance(grad, Tensor):
                grad_data = grad.data
            else:
                grad_data = grad

            if self.weight_decay != 0:
                grad_data = grad_data + self.weight_decay * param.data

            if self.momentum != 0:
                if self.momentum_buffers[i] is None:
                    self.momentum_buffers[i] = np.zeros_like(param.data)

                self.momentum_buffers[i] = (
                    self.momentum * self.momentum_buffers[i] + grad_data
                )
                grad_data = self.momentum_buffers[i]

            param.data = param.data - self.lr * grad_data

        self.step_count += 1
