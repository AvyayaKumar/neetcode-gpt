import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        # return round(your_answer, 4)
        s = 0
        for i in range(len(y_true)):
            s += y_true[i] * math.log(y_pred[i]) + (1-y_true[i]) * math.log(1-y_pred[i])   
        s /= -1*len(y_true)
        return round(s, 4)
        pass

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        # return round(your_answer, 4)
        s = 0
        for i in range(len(y_true)):
            for j in range(len(y_true[i])):
                if y_true[i][j] == 1:
                    s += math.log(y_pred[i][j])
        s /= -1 * len(y_pred)
        return round(s, 4)
        pass
