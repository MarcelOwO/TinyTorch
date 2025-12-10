# test_tensor_unittest.py

import unittest
from tensor import Tensor
import numpy as np


class TestTensorCreation(unittest.TestCase):
    # Must start with 'test_'
    def test_scalar_creation(self):
        scalar = Tensor(5.0)

        # Use built-in assertions from TestCase
        self.assertTrue(hasattr(scalar, "_data"))
        self.assertEqual(scalar._data.shape, ())
        self.assertTrue(np.array_equal(scalar._data, np.array(5.0)))

    def test_vector_creation(self):
        data = [1, 2, 3]
        vector = Tensor(data)

        self.assertEqual(vector._data.shape, (3,))
        self.assertTrue(np.array_equal(vector._data, np.array(data)))

    def test_matrix_creation(self):
        data = [[1, 2], [3, 4]]
        matrix = Tensor(data)

        self.assertEqual(matrix._data.shape, (2, 2))
        self.assertTrue(np.array_equal(matrix._data, np.array(data)))


# Allows running the tests directly from the file
if __name__ == "__main__":
    unittest.main()
