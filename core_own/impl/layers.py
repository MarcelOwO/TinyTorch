import numpy as np

from .tensor import Tensor
from .activations import ReLU, Sigmoid

XAVIER_SCALE_FACTOR = 1.0
HE_SCALE_FACTOR = 2.0

DROPOUT_MIN_PROB = 0.0
DROPOUT_MAX_PROB = 1.0


class Layer:

    def forward(self, x):

        raise NotImplementedError("Subclasses must implement forward()")

    def __call__(self, x, *args, **kwargs):

        return self.forward(x, *args, **kwargs)

    def parameters(self):

        return []

    def __repr__(self):

        return f"{self.__class__.__name__}()"


class Linear(Layer):

    def __init__(self, in_features, out_features, bias=True):

        self.in_features = in_features
        self.out_features = out_features

        scale = np.sqrt(XAVIER_SCALE_FACTOR / in_features)
        weight_data = np.random.randn(in_features, out_features) * scale
        self.weight = Tensor(weight_data, requires_grad=True)

        if bias:
            bias_data = np.zeros(out_features)
            self.bias = Tensor(bias_data, requires_grad=True)
        else:
            self.bias = None

    def forward(self, x):

        output = x.matmul(self.weight)

        if self.bias is not None:
            output = output + self.bias

        return output

    def __call__(self, x):

        return self.forward(x)

    def parameters(self):

        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params

    def __repr__(self):

        bias_str = f", bias={self.bias is not None}"
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}{bias_str})"


class Dropout(Layer):

    def __init__(self, p=0.5):

        if not DROPOUT_MIN_PROB <= p <= DROPOUT_MAX_PROB:
            raise ValueError(
                f"Dropout probability must be between {DROPOUT_MIN_PROB} and {DROPOUT_MAX_PROB}, got {p}"
            )
        self.p = p

    def forward(self, x, training=True):

        if not training or self.p == DROPOUT_MIN_PROB:

            return x

        if self.p == DROPOUT_MAX_PROB:

            return Tensor(np.zeros_like(x.data), requires_grad=x.requires_grad)

        keep_prob = 1.0 - self.p

        mask = np.random.random(x.data.shape) < keep_prob

        mask_tensor = Tensor(mask.astype(np.float32), requires_grad=False)
        scale = Tensor(np.array(1.0 / keep_prob), requires_grad=False)

        output = x * mask_tensor * scale
        return output

    def __call__(self, x, training=True):

        return self.forward(x, training)

    def parameters(self):

        return []

    def __repr__(self):
        return f"Dropout(p={self.p})"
