"""
Unified benchmark loading interface.
"""

from .digits6 import load_digits6_benchmark
from .synthetic import load_synthetic_benchmark

def load_data(benchmark_name, seed=0):
    """
    Load a benchmark dataset.
    
    Args:
        benchmark_name: One of 'digits6', 'synth5', 'synth10', 'synth20', 'synth50'
        seed: Random seed for data generation
        
    Returns:
        Dictionary with keys:
            - X_train, y_train_list: Training data
            - X_val, y_val_list: Validation data
            - X_test, y_test_list: Test data
            - num_tasks: Number of tasks K
            - input_dim: Input dimension
            - hidden_dim: Hidden layer dimension
            - task_configs: List of task configurations
            - output_dims: List of output dimensions per task
    """
    if benchmark_name == 'digits6':
        return load_digits6_benchmark(seed)
    elif benchmark_name in ['synth5', 'synth10', 'synth20', 'synth50']:
        K = int(benchmark_name.replace('synth', ''))
        return load_synthetic_benchmark(K, seed)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")
