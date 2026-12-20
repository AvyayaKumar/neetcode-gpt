import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        # X is (n, m), weights is (m,) -> return (n,) predictions
        # Round to 5 decimal places
        ans = X @ weights
        for w in range(len(ans)):
            ans[w] = round(ans[w], 5)
        return ans
        pass

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        # Compute mean squared error between predictions and ground truth
        # Round to 5 decimal places
        s = 0
        for i in range(len(model_prediction)):
            s += (model_prediction[i]-ground_truth[i])**2
        return round(s[0]/len(model_prediction), 5)


        pass
