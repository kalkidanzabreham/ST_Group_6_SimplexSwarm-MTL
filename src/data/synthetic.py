"""
Synthetic regression benchmarks: Synth-5, Synth-10, Synth-20
"""

import numpy as np
from typing import Tuple, List, Dict
import sys
sys.path.append('../..')
from src.models.multitask_network import TaskConfig


class SyntheticBenchmark:
    """Generator for synthetic multi-task regression benchmarks."""
    
    def __init__(self, num_tasks: int, task_structure_seed: int = 42):
        """
        Initialize synthetic benchmark.
        
        Args:
            num_tasks: Number of tasks (5, 10, or 20)
            task_structure_seed: Seed for task structure (fixed across all runs)
        """
        self.K = num_tasks
        self.input_dim = 20
        self.num_latent = 8
        
        # Generate fixed task structure
        rng = np.random.default_rng(task_structure_seed)
        
        # Matrix A: 8 x 20 (latent factors)
        self.A = rng.normal(0, 1, (self.num_latent, self.input_dim))
        
        # Task-specific parameters
        self.c = []  # 8 x 1 vectors
        self.q = []  # 20 x 1 vectors
        self.s = []  # Scales
        self.sigma = []  # Noise levels
        
        for k in range(self.K):
            self.c.append(rng.normal(0, 1, self.num_latent))
            self.q.append(rng.normal(0, 1, self.input_dim))
            self.s.append(10 ** rng.uniform(-1, 1.5))
            self.sigma.append(rng.uniform(0.1, 1.0))
    
    def generate_data(self, n_samples: int, data_seed: int) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Generate synthetic data for all tasks.
        
        Args:
            n_samples: Number of samples to generate
            data_seed: Seed for data generation (inputs and noise)
            
        Returns:
            X: Inputs (n_samples, 20)
            y_list: List of targets for each task
        """
        rng = np.random.default_rng(data_seed)
        
        # Sample inputs
        X = rng.normal(0, 1, (n_samples, self.input_dim))
        
        # Compute latent factors
        u = np.tanh(X @ self.A.T)  # (n_samples, 8)
        
        # Generate targets for each task
        y_list = []
        for k in range(self.K):
            # Linear combination of latent factors
            linear_term = u @ self.c[k]
            
            # Sinusoidal term
            sin_term = 0.5 * np.sin(X @ self.q[k])
            
            # Noise
            noise = rng.normal(0, 1, n_samples)
            
            # Combine
            y_k = self.s[k] * (linear_term + sin_term + self.sigma[k] * noise)
            
            y_list.append(y_k)
        
        return X, y_list


def load_synthetic_benchmark(
    num_tasks: int,
    seed: int,
    n_train: int = 600,
    n_val: int = 300,
    n_test: int = 600
) -> Dict:
    """
    Load synthetic benchmark with train/val/test splits.
    
    Args:
        num_tasks: Number of tasks (5, 10, or 20)
        seed: Random seed for data generation
        n_train: Training set size
        n_val: Validation set size
        n_test: Test set size
        
    Returns:
        Dictionary containing all data, tasks, and metadata
    """
    benchmark = SyntheticBenchmark(num_tasks, task_structure_seed=42)
    
    # Generate data for each split with different seeds
    rng = np.random.default_rng(seed)
    train_seed = int(rng.integers(0, 1000000))
    val_seed = int(rng.integers(0, 1000000))
    test_seed = int(rng.integers(0, 1000000))
    
    X_train, y_train_list = benchmark.generate_data(n_train, train_seed)
    X_val, y_val_list = benchmark.generate_data(n_val, val_seed)
    X_test, y_test_list = benchmark.generate_data(n_test, test_seed)
    
    # Standardize inputs using training statistics
    X_mean = np.mean(X_train, axis=0)
    X_std = np.std(X_train, axis=0) + 1e-8
    
    X_train = (X_train - X_mean) / X_std
    X_val = (X_val - X_mean) / X_std
    X_test = (X_test - X_mean) / X_std
    
    # Center regression targets using training statistics
    y_train_processed = []
    y_val_processed = []
    y_test_processed = []
    y_means = []
    y_stds = []
    
    for k in range(num_tasks):
        y_mean = np.mean(y_train_list[k])
        y_std = np.std(y_train_list[k])
        
        y_train_processed.append(y_train_list[k] - y_mean)
        y_val_processed.append(y_val_list[k] - y_mean)
        y_test_processed.append(y_test_list[k] - y_mean)
        
        y_means.append(y_mean)
        y_stds.append(y_std)
    
    # Create task configs (all regression)
    task_configs = [
        TaskConfig(name=f"task_{k+1}", type="regression", output_dim=1)
        for k in range(num_tasks)
    ]
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train_list': y_train_processed,
        'y_val_list': y_val_processed,
        'y_test_list': y_test_processed,
        'task_configs': task_configs,
        'preprocessing_stats': {
            'X_mean': X_mean,
            'X_std': X_std,
            'y_means': y_means,
            'y_stds': y_stds
        },
        'num_tasks': num_tasks,
        'input_dim': 20,
        'split_sizes': {
            'train': n_train,
            'val': n_val,
            'test': n_test
        }
    }


if __name__ == "__main__":
    print("Testing synthetic benchmarks...")
    
    for K in [5, 10, 20]:
        print(f"\nSynth-{K}:")
        data = load_synthetic_benchmark(K, seed=0)
        print(f"  Input dim: {data['input_dim']}")
        print(f"  Num tasks: {data['num_tasks']}")
        print(f"  Split sizes: {data['split_sizes']}")
        print(f"  X_train shape: {data['X_train'].shape}")
        print(f"  y_train[0] shape: {data['y_train_list'][0].shape}")
    
    print("\nSynthetic benchmark test passed!")
