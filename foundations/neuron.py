import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        # x: 1D input array
        # w: 1D weight array (same length as x)
        # b: scalar bias
        # activation: "sigmoid" or "relu"
        #
        # Pre-activation: z = dot(x, w) + b
        # Sigmoid: σ(z) = 1 / (1 + exp(-z))
        # ReLU: max(0, z)
        # return round(your_answer, 5)

        #pre activation
        s = 0
        for xi, wi in zip(x, w):
            s += xi*wi
        s += b
        # print(s)
        if activation == "sigmoid":
            s = 1 / (1 + math.exp(-1*s))
        else:
            # print("hello")
            s = max(0.0, s)
        return round(s, 5)
        pass
