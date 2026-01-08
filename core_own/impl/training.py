import numpy as np
import pickle
import time
from typing import Dict, List, Optional, Tuple, Any, Callable
from pathlib import Path
import sys
import os


from core_own.impl.tensor import Tensor
from core_own.impl.layers import Linear
from core_own.impl.losses import EPSILON, MSELoss, CrossEntropyLoss
from core_own.impl.optimizers import SGD, AdamW

DEFAULT_MAX_LR = 0.1
DEFAULT_MIN_LR = 0.01
DEFAULT_TOTAL_EPOCHS = 100


class CosineSchedule:

    def __init__(self, max_lr, min_lr, total_epochs):
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.total_epochs = total_epochs

    def get_lr(self, epoch):

        cos_factor = (1 + np.cos(np.pi * epoch / self.total_epochs)) / 2
        return self.min_lr + (self.max_lr - self.min_lr) * cos_factor


def clip_grad_norm(parameters: List, max_norm: float = 1.0) -> float:
    total_sq_sum = 0
    for param in parameters:
        if param.grad is None:
            continue

        total_sq_sum += np.sum(np.square(param.grad))

    total_norm = np.sqrt(total_sq_sum)

    if total_norm > max_norm:
        clip_coef = max_norm / (total_norm + EPSILON)
    else:
        clip_coef = 1

    for param in parameters:
        if param.grad is not None:
            param.grad *= clip_coef

    return total_norm


class Trainer:

    def __init__(self, model, optimizer, loss_fn, scheduler=None, grad_clip_norm=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        self.grad_clip_norm = grad_clip_norm

        self.epoch = 0
        self.step = 0
        self.training_epoch = True

        self.history = {"train_loss": [], "eval_loss": [], "learning_rates": []}

    def train_epoch(self, dataloader, accumulation_steps=1):

        self.model.training = True
        self.training_mode = True

        total_loss = 0.0
        num_batches = 0
        accumulated_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(dataloader):

            outputs = self.model.forward(inputs)
            loss = self.loss_fn.forward(outputs, targets)

            scaled_loss = loss.data / accumulation_steps
            accumulated_loss += scaled_loss

            loss.backward()

            if (batch_idx + 1) % accumulation_steps == 0:

                if self.grad_clip_norm is not None:
                    params = self.model.parameters()
                    clip_grad_norm(params, self.grad_clip_norm)

                self.optimizer.step()
                self.optimizer.zero_grad()

                total_loss += accumulated_loss
                accumulated_loss = 0.0
                num_batches += 1
                self.step += 1

        if accumulated_loss > 0:
            if self.grad_clip_norm is not None:
                params = self.model.parameters()
                clip_grad_norm(params, self.grad_clip_norm)

            self.optimizer.step()
            self.optimizer.zero_grad()
            total_loss += accumulated_loss
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        self.history["train_loss"].append(avg_loss)

        if self.scheduler is not None:
            current_lr = self.scheduler.get_lr(self.epoch)

            self.optimizer.lr = current_lr
            self.history["learning_rates"].append(current_lr)

        self.epoch += 1
        return avg_loss

    def evaluate(self, dataloader):

        self.model.training = False
        self.training_mode = False

        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in dataloader:

            outputs = self.model.forward(inputs)
            loss = self.loss_fn.forward(outputs, targets)

            total_loss += loss.data

            if len(outputs.data.shape) > 1:
                predictions = np.argmax(outputs.data, axis=1)
                if len(targets.data.shape) == 1:
                    correct += np.sum(predictions == targets.data)
                else:
                    correct += np.sum(predictions == np.argmax(targets.data, axis=1))
                total += len(predictions)

        avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0

        self.history["eval_loss"].append(avg_loss)

        return avg_loss, accuracy

    def save_checkpoint(self, path: str):

        checkpoint = {
            "epoch": self.epoch,
            "step": self.step,
            "model_state": self._get_model_state(),
            "optimizer_state": self._get_optimizer_state(),
            "scheduler_state": self._get_scheduler_state(),
            "history": self.history,
            "training_mode": self.training_mode,
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(checkpoint, f)

    def load_checkpoint(self, path: str):

        with open(path, "rb") as f:
            checkpoint = pickle.load(f)

        self.epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]
        self.history = checkpoint["history"]
        self.training_mode = checkpoint["training_mode"]

        if "model_state" in checkpoint:
            self._set_model_state(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            self._set_optimizer_state(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            self._set_scheduler_state(checkpoint["scheduler_state"])

    def _get_model_state(self):

        return {i: param.data.copy() for i, param in enumerate(self.model.parameters())}

    def _set_model_state(self, state):

        for i, param in enumerate(self.model.parameters()):
            if i in state:
                param.data = state[i].copy()

    def _get_optimizer_state(self):

        state = {}

        state["lr"] = self.optimizer.lr

        if hasattr(self.optimizer, "has_momentum") and self.optimizer.has_momentum():
            momentum_state = self.optimizer.get_momentum_state()
            if momentum_state is not None:
                state["momentum_buffers"] = momentum_state
        return state

    def _set_optimizer_state(self, state):

        if "lr" in state:

            self.optimizer.lr = state["lr"]

        if "momentum_buffers" in state:
            if (
                hasattr(self.optimizer, "has_momentum")
                and self.optimizer.has_momentum()
            ):
                self.optimizer.set_momentum_state(state["momentum_buffers"])

    def _get_scheduler_state(self):

        if self.scheduler is None:
            return None
        return {
            "max_lr": getattr(self.scheduler, "max_lr", None),
            "min_lr": getattr(self.scheduler, "min_lr", None),
            "total_epochs": getattr(self.scheduler, "total_epochs", None),
        }

    def _set_scheduler_state(self, state):

        if state is None or self.scheduler is None:
            return

        for key, value in state.items():
            if hasattr(self.scheduler, key):
                setattr(self.scheduler, key, value)
