import numpy as np
from numpy.typing import NDArray


class Solution:
    
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: 1 / (1 + e^(-z))
        # return np.round(your_answer, 5
        ans = []
        for element in z:
            new_element = 1 / (1 + math.exp(element*-1))
            new_element = np.round(new_element, 5)
            ans.append(new_element)
        return ans
        pass

    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: max(0, z) element-wise
        ans = []
        for element in z:
            new_element = max(0.0, element)
            new_element = np.round(new_element, 5)
            ans.append(new_element)
        return ans
        pass
