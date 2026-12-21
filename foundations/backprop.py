import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)
        z = 0
        for xi, wi in zip(x, w):
            z += xi*wi
        z += b
        y_hat = 1 / (1 + math.exp(-1*z))
        L = 0.5*((y_hat-y_true)**2)
        cons = round((y_hat - y_true) * math.exp(-1*z) * (y_hat)**2, 5)
        derivs = []
        for xi in x:
            derivs.append(round(cons*xi,5))
        return (derivs, cons)
        
        pass
