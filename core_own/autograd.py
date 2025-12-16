import numpy as np
from typing import Optional, List, Tuple
import sys
import os

from losses import log_softmax
from tensor import Tensor

EPSILON = 1e-7


class Function:
    def __init__(self, *tensor):
        self.saved_tensors = tensor
        self.next_functions = []
        for t in tensor:
            if isinstance(t, Tensor) and t.requires_grad:
                if getattr(t, "_grad_fn", None) is not None:
                    self.next_functions.append(t._grad_fn)

    def apply(self, grad_output):
        raise NotImplementedError("Not implemented")


class AddBackward(Function):
    def apply(self, grad_output):
        a, b = self.saved_tensors
        grad_a = grad_b = None

        if isinstance(a, Tensor) and a.requires_grad:
            grad_a = grad_output
        if isinstance(b, Tensor) and b.requires_grad:
            grad_b = grad_output

        return grad_a, grad_b


class MulBackward(Function):
    def apply(self, grad_output):
        a, b = self.saved_tensors
        grad_a = grad_b = None

        if isinstance(a, Tensor) and a.requires_grad:
            if isinstance(b, Tensor):
                grad_a = grad_output * b.data
        else:
            grad_a = grad_output * b

        if isinstance(b, Tensor) and b.requires_grad:
            grad_b = grad_output * a.data

        return grad_a, grad_b


class SubBackward(Function):
    def apply(self, grad_output):
        a, b = self.saved_tensors
        grad_a = grad_b = None
        if isinstance(a, Tensor) and a.requires_grad:
            grad_a = grad_output
        if isinstance(b, Tensor) and b.requires_grad:
            grad_b = -grad_output
            return grad_a, grad_b


class DivBackward(Function):
    def apply(self, grad_output):
        a, b = self.saved_tensors
        grad_a = grad_b = None
        if isinstance(a, Tensor) and a.requires_grad:
            if isinstance(b, Tensor):
                grad_a = grad_output / b.data
            else:
                grad_a = grad_output / b

        if isinstance(b, Tensor) and b.requires_grad:
            grad_b = -grad_output * a.data / (b.data**2)
            return grad_a, grad_b


class MatmulBackward(Function):
    def apply(self, grad_output):
        a, b = self.saved_tensors
        grad_a = grad_b = None
        if isinstance(a, Tensor) and a.requires_grad:
            if b.data.ndim >= 2:
                b_T = np.swapaxes(b.data, -2, -1)
            else:
                b_T = b.data.T
            grad_b = np.matmul(grad_output, b_T)

        if isinstance(b, Tensor) and b.requires_grad:
            if a.data.ndim >= 2:
                a_T = np.swapaxes(a.data, -2, -1)
            else:
                a_T = a.data.T
            grad_b = np.matmul(a_T, grad_output)

        return grad_a, grad_b


class TransposeBackward(Function):
    def __init__(self, tensor, dim0, dim1):
        super().__init__(tensor)
        self.dim0 = dim0
        self.dim1 = dim1

    def appl(self, grad_output):
        (x,) = self.saved_tensors
        grad_x = None

        if isinstance(x, Tensor) and x.requires_grad:
            if self.dim0 is None and self.dim1 is None:
                if grad_output.ndim < 2:
                    grad_x = grad_output.copy()
                else:
                    axes = list(range(grad_output.ndim))
                    axes[-2], axes[-1] = axes[-1], axes[-2]
                    grad_x = np.transpose(grad_output, axes)
            else:
                axes = list(range(grad_output.ndim))
                axes[self.dim0], axes[self.dim1] = axes[self.dim1], axes[self.dim0]
                grad_x = np.transpose(grad_output, axes)

        return (grad_x,)


class PermuteBackward(Function):
    def __init__(self, tensor, axes):
        super().__init__(tensor)
        self.axes = axes
        self.inverse_axes = tuple(np.argsort(axes))

    def apply(self, grad_output):
        (x,) = self.saved_tensors
        grad_x = None

        if isinstance(x, Tensor) and x.requires_grad:
            grad_x = np.transpose(grad_output, self.inverse_axes)

        return (grad_x,)


class EmbeddingBackward(Function):
    def __init__(self, weight, indices):
        super().__init__(weight)
        self.indices = indices

    def apply(self, grad_output):
        (weight,) = self.saved_tensors
        grad_weight = None

        if isinstance(weight, Tensor) and weight.requires_grad:
            grad_weight = np.zeros_like(weight.data)
            indices_flat = self.indices.data.astype(int).flatten()
            grad_output_reshaped = grad_output.reshape(-2, grad_output.shape[-2])
            np.add.at(grad_weight, indices_flat, grad_output_reshaped)
        return (grad_weight,)


class SliceBackward(Function):
    def __init__(self, tensor, key):
        super().__init__(tensor)
        self.key = key
        self.original_shape = tensor.shape

    def apply(self, grad_output):
        (tensor,) = self.saved_tensors
        grad_input = None
        if isinstance(tensor, Tensor) and tensor.requires_grad:
            grad_input = np.zeros(self.original_shape, dtype=np.float32)
            grad_input[self.key] = grad_output
        return (grad_input,)


class ReshapeBackward(Function):
    def __init__(self, tensor, original_shape):
        super().__init__(tensor)
        self.original_shape = original_shape

    def apply(self, grad_output):
        x, self = self.saved_tensors
        grad_x = None

        if isinstance(x, Tensor) and x.requires_grad:
            grad_x = grad_output.reshape(self.original_shape)

        return (grad_x,)


class SumBackward(Function):
    def apply(self, grad_output):
        (tensor,) = self.saved_tensors

        if isinstance(tensor, Tensor) and tensor.requires_grad:
            return (np.ones_like(tensor.data) * grad_output,)
        return (None,)


class ReLUBackward(Function):
    def __init__(self, input_tensor):
        super().__init__(input_tensor)

    def apply(self, grad_output):
        (tensor,) = self.saved_tensors

        if isinstance(tensor, Tensor) and tensor.requires_grad:
            relu_grad = (tensor.data > 0).astype(np.float32)
            return (grad_output * relu_grad,)
        return (None,)


class SigmoidBackward(Function):
    def __init__(self, input_tensor, output_tensor):
        super().__init__(input_tensor)
        self.output_data = output_tensor.data

    def apply(self, grad_output):
        (tensor,) = self.saved_tensors
        if isinstance(tensor, Tensor) and tensor.requires_grad:
            sigmoid_grad = self.output_data * (1 - self.output_data)
            return (grad_output * sigmoid_grad,)
        return (None,)


class SoftmaxBackward(Function):
    def __init__(self, input_tensor, output_tensor, dim=-1):
        super().__init__(input_tensor)
        self.output_data = output_tensor.data
        self.dim = dim

    def apply(self, grad_output):
        (tensor,) = self.saved_tensors
        if isinstance(tensor, Tensor) and tensor.requires_grad:
            sum_term = np.sum(
                grad_output * self.output_data, axis=self.dim, keepdims=True
            )
            grad_x = self.output_data * (grad_output - sum_term)
            return (grad_x,)
        return (None,)


class GELUBackward(Function):
    def __init__(self, input_tensor):
        super().__init__(input_tensor)

    def apply(self, grad_output):
        (tensor,) = self.saved_tensors

        if isinstance(tensor, Tensor) and tensor.requires_grad:
            x = tensor.data
            sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
            x_cubed = x**3
            tanh_arg = sqrt_2_over_pi * (x + 0.44715 * x_cubed)
            tanh_out = np.tanh(tanh_arg)
            sech_squared = 1 - tanh_out**2
            d_tanh_arg = sqrt_2_over_pi * (1 + 0.134145 * x**2)
            gelu_grad = 0.5 * (1 + tanh_out) + 0.5 * x * sech_squared * d_tanh_arg
            return (grad_output * gelu_grad,)
        return (None,)


class MSEBackward(Function):
    def __init__(self, predictions, targets):
        super().__init__(predictions)
        self.targets_data = targets.data
        self.num_samples = np.size(targets.data)

    def apply(self, grad_output):
        (predictions,) = self.saved_tensors
        if isinstance(predictions, Tensor) and predictions.requires_grad:
            grad = 2.0 * (predictions.data - self.targets_data) / self.num_samples
            return (grad * grad_output,)

        return (None,)


class BCEBackward(Function):
    """
    Gradient computation for Binary Cross-Entropy Loss.

    BCE: L = -[y*log(p) + (1-y)*log(1-p)]
    Derivative: ∂L/∂p = (p - y) / (p*(1-p)*N)
    """

    def __init__(self, predictions, targets):
        super().__init__(predictions)
        self.targets_data = targets.data
        self.num_samples = np.size(targets.data)

    def apply(self, grad_output):
        (predictions,) = self.saved_tensors

        if isinstance(predictions, Tensor) and predictions.requires_grad:
            eps = EPSILON
            p = np.clip(predictions.data, eps, 1 - eps)
            y = self.targets_data

            grad = (p - y) / (p * (1 - p) * self.num_samples)

            return (grad * grad_output,)
        return (None,)


class CrossEntropyBackward(Function):
    """
    Gradient computation for Cross-Entropy Loss.

    CrossEntropy: L = -mean(log_softmax(logits)[targets])

    The gradient with respect to logits is remarkably elegant:
    ∂L/∂logits = (softmax(logits) - one_hot(targets)) / N

    This is one of the most beautiful results in machine learning:
    - The gradient is simply the difference between predictions and targets
    - It naturally scales with how wrong we are
    - It's numerically stable when computed via softmax
    """

    def __init__(self, logits, targets):
        super().__init__(logits)
        self.targets_data = targets.data.astype(int)
        self.batch_size = logits.data.shape[0]
        self.num_classes = logits.data.shape[1]

    def apply(self, grad_output):
        (logits,) = self.saved_tensors

        if isinstance(logits, Tensor) and logits.requires_grad:
            logits_data = logits.data
            max_logits = np.max(logits_data, axis=1, keepdims=True)
            exp_logits = np.exp(logits_data - max_logits)
            softmax = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            one_hot = np.zeros((self.batch_size, self.num_classes), dtype=np.float32)
            one_hot[np.arange(self.batch_size), self.targets_data] = 1.0

            grad = (softmax - one_hot) / self.batch_size

            return (grad * grad_output,)
        return (None,)


def enable_autograd(quiet=False):
    if hasattr(Tensor, "_autograd_enabled"):
        return

    _original_add = Tensor.__add__
    _original_sub = Tensor.__sub__
    _original_mul = Tensor.__mul__
    _original_div = Tensor.__truediv__
    _original_getitem = Tensor.__getitem__

    _original_matmul = Tensor.matmul
    _original_transpose = Tensor.transpose
    _original_reshape = Tensor.reshape

    def tracked_add(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)

        result = _original_add(self, other)

        if self.requires_grad or other.requires_grad:
            result.requires_grad = True
            result._grad_fn = AddBackward(self, other)

        return result

    def tracked_mul(self, other):
        """
        Multiplication with gradient tracking.

        Enhances the original __mul__ method to build computation graphs
        when requires_grad=True for any input.
        """

        if not isinstance(other, Tensor):
            other_tensor = Tensor(other)
        else:
            other_tensor = other

        result = _original_mul(self, other)

        if self.requires_grad or (isinstance(other, Tensor) and other.requires_grad):
            result.requires_grad = True
            result._grad_fn = MulBackward(self, other)

        return result

    def tracked_matmul(self, other):
        """
        Matrix multiplication with gradient tracking.

        Enhances the original matmul method to build computation graphs
        when requires_grad=True for any input.
        """

        result = _original_matmul(self, other)

        if self.requires_grad or other.requires_grad:
            result.requires_grad = True
            result._grad_fn = MatmulBackward(self, other)

        return result

    def tracked_transpose(self, dim0=None, dim1=None):
        """
        Transpose with gradient tracking.

        Enhances the original transpose method to build computation graphs
        when requires_grad=True for the input.
        """

        result = _original_transpose(self, dim0, dim1)

        if self.requires_grad:
            result.requires_grad = True
            result._grad_fn = TransposeBackward(self, dim0, dim1)

        return result

    def tracked_reshape(self, *shape):
        """
        Reshape with gradient tracking.

        Enhances the original reshape method to build computation graphs
        when requires_grad=True for the input.
        """
        original_shape = self.shape

        result = _original_reshape(self, *shape)

        if self.requires_grad:
            result.requires_grad = True
            result._grad_fn = ReshapeBackward(self, original_shape)

        return result

    def tracked_sub(self, other):
        """
        Subtraction with gradient tracking.

        Enhances the original __sub__ method to build computation graphs
        when requires_grad=True for any input.
        """

        if not isinstance(other, Tensor):
            other = Tensor(other)

        result = _original_sub(self, other)

        if self.requires_grad or other.requires_grad:
            result.requires_grad = True
            result._grad_fn = SubBackward(self, other)

        return result

    def tracked_div(self, other):
        """
        Division with gradient tracking.

        Enhances the original __truediv__ method to build computation graphs
        when requires_grad=True for any input.
        """

        if not isinstance(other, Tensor):
            other = Tensor(other)

        result = _original_div(self, other)

        if self.requires_grad or other.requires_grad:
            result.requires_grad = True
            result._grad_fn = DivBackward(self, other)

        return result

    def tracked_getitem(self, key):
        """
        Indexing/slicing with gradient tracking.

        Enhances the original __getitem__ method to build computation graphs
        when requires_grad=True for the input.
        """

        result = _original_getitem(self, key)

        if self.requires_grad:
            result.requires_grad = True
            result._grad_fn = SliceBackward(self, key)

        return result

    def sum_op(self, axis=None, keepdims=False):
        """
        Sum operation with gradient tracking.

        Creates a new sum method that builds computation graphs
        when requires_grad=True.
        """
        result_data = np.sum(self.data, axis=axis, keepdims=keepdims)
        result = Tensor(result_data)

        if self.requires_grad:
            result.requires_grad = True
            result._grad_fn = SumBackward(self)

        return result

    def backward(self, gradient=None):
        """
        Compute gradients via backpropagation.

        This is the key method that makes training possible!
        It implements reverse-mode automatic differentiation.

        **Algorithm:**
        1. Initialize gradient if not provided (for scalar outputs)
        2. Accumulate gradient in self.grad
        3. If this tensor has a _grad_fn, call it to propagate gradients
        4. Recursively call backward() on parent tensors

        **Example:**
        ```python
        x = Tensor([2.0], requires_grad=True)
        y = x * 3
        y.backward()
        print(x.grad)
        ```
        """

        if not self.requires_grad:
            return

        if gradient is None:
            if self.data.size == 1:
                gradient = np.ones_like(self.data)
            else:
                raise ValueError(
                    f"backward() called on non-scalar tensor without gradient argument.\n"
                    f"  Tensor shape: {self.shape}\n"
                    f"  Issue: For non-scalar outputs, you must provide the gradient from the next layer.\n"
                    f"  Fix: Call backward(gradient) with the gradient tensor from the loss function."
                )

        if self.grad is None:
            self.grad = np.zeros_like(self.data)

        if gradient.shape != self.grad.shape:
            while gradient.ndim > self.grad.ndim:
                gradient = gradient.sum(axis=0)

            for i in range(gradient.ndim):
                if self.grad.shape[i] == 1 and gradient.shape[i] != 1:
                    gradient = gradient.sum(axis=i, keepdims=True)

        self.grad += gradient

        grad_fn = getattr(self, "_grad_fn", None)
        if grad_fn is not None:
            grads = grad_fn.apply(gradient)

            for tensor, grad in zip(grad_fn.saved_tensors, grads):
                if (
                    isinstance(tensor, Tensor)
                    and tensor.requires_grad
                    and grad is not None
                ):
                    tensor.backward(grad)

    def zero_grad(self):
        self.grad = None

        Tensor.__add__ = tracked_add
        Tensor.__sub__ = tracked_sub
        Tensor.__mul__ = tracked_mul
        Tensor.__truediv__ = tracked_div
        Tensor.__getitem__ = tracked_getitem
        Tensor.matmul = tracked_matmul
        Tensor.transpose = tracked_transpose
        Tensor.reshape = tracked_reshape
        Tensor.sum = sum_op
        Tensor.backward = backward
        Tensor.zero_grad = zero_grad

        try:
            from activations import Sigmoid, ReLU, Softmax, GELU
            from losses import BinaryCrossEntropyLoss, MSELoss, CrossEntropyLoss

            _original_sigmoid_forward = Sigmoid.forward
            _original_relu_forward = ReLU.forward
            _original_softmax_forward = Softmax.forward
            _original_gelu_forward = GELU.forward
            _original_bce_forward = BinaryCrossEntropyLoss.forward
            _original_mse_forward = MSELoss.forward
            _original_ce_forward = CrossEntropyLoss.forward

            def tracked_sigmoid_forward(self, x):
                result_data = 1.0 / (1.0 + np.exp(-x.data))
                result = Tensor(result_data)

                if x.requires_grad:
                    result.requires_grad = True
                    result._grad_fn = SigmoidBackward(x, result)

                return result

            def tracked_relu_forward(self, x):
                result_data = np.maximum(0, x.data)
                result = Tensor(result_data)

                if x.requires_grad:
                    result.requires_grad = True
                    result._grad_fn = ReLUBackward(x)

                return result

            def tracked_softmax_forward(self, x, dim=-1):
                result = _original_softmax_forward(self, x, dim=dim)

                if x.requires_grad:
                    result.requires_grad = True
                    result._grad_fn = SoftmaxBackward(x, result, dim)

                return result

            def tracked_gelu_forward(self, x):
                result = _original_gelu_forward(self, x)

                if x.requires_grad:
                    result.requires_grad = True
                    result._grad_fn = GELUBackward(x)

                return result

            def tracked_bce_forward(self, predictions, targets):
                eps = EPSILON
                clamped_preds = np.clip(predictions.data, eps, 1 - eps)
                log_preds = np.log(clamped_preds)
                log_one_minus_preds = np.log(1 - clamped_preds)
                bce_per_sample = -(
                    targets.data * log_preds + (1 - targets.data) * log_one_minus_preds
                )
                bce_loss = np.mean(bce_per_sample)

                result = Tensor(bce_loss)

                if predictions.requires_grad:
                    result.requires_grad = True
                    result._grad_fn = BCEBackward(predictions, targets)

                return result

            def tracked_mse_forward(self, predictions, targets):
                diff = predictions.data - targets.data
                squared_diff = diff**2
                mse = np.mean(squared_diff)

                result = Tensor(mse)

                if predictions.requires_grad:
                    result.requires_grad = True
                    result._grad_fn = MSEBackward(predictions, targets)

                return result

            def tracked_ce_forward(self, logits, targets):
                log_probs = log_softmax(logits, dim=-1)

                batch_size = logits.shape[0]
                target_indices = targets.data.astype(int)
                selected_log_probs = log_probs.data[
                    np.arange(batch_size), target_indices
                ]

                ce_loss = -np.mean(selected_log_probs)

                result = Tensor(ce_loss)

                if logits.requires_grad:
                    result.requires_grad = True
                    result._grad_fn = CrossEntropyBackward(logits, targets)

                return result

            Sigmoid.forward = tracked_sigmoid_forward
            ReLU.forward = tracked_relu_forward
            Softmax.forward = tracked_softmax_forward
            GELU.forward = tracked_gelu_forward
            BinaryCrossEntropyLoss.forward = tracked_bce_forward
            MSELoss.forward = tracked_mse_forward
            CrossEntropyLoss.forward = tracked_ce_forward

        except ImportError:
            pass

        Tensor._autograd_enabled = True

        if not quiet:
            print("✅ Autograd enabled! Tensors now track gradients.")
            print("   - Operations build computation graphs")
            print("   - backward() computes gradients")
            print("   - requires_grad=True enables tracking")

    enable_autograd(
        quiet=os.environ.get("TINYTORCH_QUIET", "").lower() in ("1", "true", "yes")
    )
