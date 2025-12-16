import numpy as np
import autograd
from tensor import Tensor


def test():
    print("Testing and stuff")

    x = Tensor([2.0], requires_grad=True)
    y = x * 3
    z = y + 1

    z.backward()

    assert np.allclose(x.grad, [3.0]), f"Expected [3.0], got {x.grad}"


if __name__ == "__main__":
    test()
