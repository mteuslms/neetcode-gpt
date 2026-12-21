import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)

        h = x
        for i in range(len(weights)):
        # Compute the linear result from h, weights[i], and biases[i].
        # Apply ReLU only if i is before the last layer.
        # Store the result back in h.
            h = np.dot(h,weights[i]) + biases[i]
            if (i+1) != len(weights):
                h = np.maximum(0, h)
        return np.round(h,5)
