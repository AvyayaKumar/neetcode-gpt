import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        max_z = z[0]
        for z_ele in z:
            max_z = max(max_z, z_ele)
        sub_arr = np.ones(len(z)) * max_z
        z_sub = z - sub_arr
        softmax = []
        z_sum = 0
        for z_ele in z_sub:
            z_sum += math.exp(z_ele)
        for z_ele in z_sub:
            softmax.append(math.exp(z_ele)/z_sum)
        return np.round(softmax, 4)
        pass
