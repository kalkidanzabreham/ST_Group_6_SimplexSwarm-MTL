"""Equal weights baseline."""
import numpy as np

def get_equal_weights(num_tasks: int) -> np.ndarray:
    """Return uniform weights: 1/K for each task."""
    return np.ones(num_tasks) / num_tasks
