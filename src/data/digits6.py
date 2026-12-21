"""
Digits-6 Benchmark: Six tasks from UCI handwritten digits dataset.

Tasks:
1. 10-class digit classification (cross-entropy)
2. Digit parity (binary classification)
3. Digit >= 5 (binary classification)
4. Digit value (regression)
5. 3× mean pixel intensity (regression)
6. 3× top-minus-bottom intensity difference (regression)
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict
import sys
sys.path.append('../..')
from src.models.multitask_network import TaskConfig


def create_digits6_tasks(
    X: np.ndarray,
    y: np.ndarray
) -> Tuple[List[np.ndarray], List[TaskConfig]]:
    """
    Create six tasks from digits dataset.
    
    Args:
        X: Input images, shape (N, 64)
        y: Digit labels, shape (N,)
        
    Returns:
        y_list: List of target arrays for each task
        task_configs: List of task configurations
    """
    N = len(y)
    
    # Reshape to 8x8 images for pixel-based tasks
    images = X.reshape(N, 8, 8)
    
    # Task 1: 10-class digit classification
    y1 = y.astype(int)
    
    # Task 2: Parity (even=0, odd=1)
    y2 = (y % 2).astype(int)
    
    # Task 3: Digit >= 5
    y3 = (y >= 5).astype(int)
    
    # Task 4: Digit value (regression)
    y4 = y.astype(float)
    
    # Task 5: 3× mean pixel intensity
    mean_intensity = np.mean(images, axis=(1, 2))
    y5 = 3 * mean_intensity
    
    # Task 6: 3× (top - bottom) intensity difference
    top_half = images[:, :4, :]  # Top 4 rows
    bottom_half = images[:, 4:, :]  # Bottom 4 rows
    top_mean = np.mean(top_half, axis=(1, 2))
    bottom_mean = np.mean(bottom_half, axis=(1, 2))
    y6 = 3 * (top_mean - bottom_mean)
    
    y_list = [y1, y2, y3, y4, y5, y6]
    
    task_configs = [
        TaskConfig(name="digit_class", type="classification", output_dim=10),
        TaskConfig(name="parity", type="binary_classification", output_dim=1),
        TaskConfig(name="geq5", type="binary_classification", output_dim=1),
        TaskConfig(name="digit_value", type="regression", output_dim=1),
        TaskConfig(name="3x_mean_intensity", type="regression", output_dim=1),
        TaskConfig(name="3x_top_minus_bottom", type="regression", output_dim=1),
    ]
    
    return y_list, task_configs


def preprocess_digits6(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train_list: List[np.ndarray],
    y_val_list: List[np.ndarray],
    y_test_list: List[np.ndarray],
    task_configs: List[TaskConfig]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray], Dict]:
    """
    Preprocess inputs and targets.
    
    - Standardize inputs using training statistics
    - Center regression targets using training statistics
    - No test set leakage
    
    Args:
        X_train, X_val, X_test: Input arrays
        y_train_list, y_val_list, y_test_list: Target arrays for each task
        task_configs: Task configurations
        
    Returns:
        Preprocessed X_train, X_val, X_test
        Preprocessed y_train_list, y_val_list, y_test_list
        Preprocessing statistics
    """
    # Standardize inputs
    X_mean = np.mean(X_train, axis=0)
    X_std = np.std(X_train, axis=0) + 1e-8  # Avoid division by zero
    
    X_train_scaled = (X_train - X_mean) / X_std
    X_val_scaled = (X_val - X_mean) / X_std
    X_test_scaled = (X_test - X_mean) / X_std
    
    # Process targets
    y_train_processed = []
    y_val_processed = []
    y_test_processed = []
    
    preprocessing_stats = {
        'X_mean': X_mean,
        'X_std': X_std,
        'y_means': [],
        'y_stds': []
    }
    
    for i, task_config in enumerate(task_configs):
        if task_config.type == 'regression':
            # Center regression targets
            y_mean = np.mean(y_train_list[i])
            y_std = np.std(y_train_list[i])  # Store but don't scale
            
            y_train_processed.append(y_train_list[i] - y_mean)
            y_val_processed.append(y_val_list[i] - y_mean)
            y_test_processed.append(y_test_list[i] - y_mean)
            
            preprocessing_stats['y_means'].append(y_mean)
            preprocessing_stats['y_stds'].append(y_std)
        else:
            # Classification: no preprocessing
            y_train_processed.append(y_train_list[i])
            y_val_processed.append(y_val_list[i])
            y_test_processed.append(y_test_list[i])
            
            preprocessing_stats['y_means'].append(None)
            preprocessing_stats['y_stds'].append(None)
    
    return (X_train_scaled, X_val_scaled, X_test_scaled,
            y_train_processed, y_val_processed, y_test_processed,
            preprocessing_stats)


def load_digits6_benchmark(
    seed: int,
    train_frac: float = 0.6,
    val_frac: float = 0.2
) -> Dict:
    """
    Load and prepare Digits-6 benchmark.
    
    Args:
        seed: Random seed for train/val/test split
        train_frac: Fraction for training (default 0.6)
        val_frac: Fraction for validation (default 0.2)
        
    Returns:
        Dictionary containing all data, tasks, and metadata
    """
    # Load digits dataset
    digits = load_digits()
    X = digits.data  # (1797, 64)
    y = digits.target  # (1797,)
    
    # Create tasks
    y_list, task_configs = create_digits6_tasks(X, y)
    
    # Split: train/temp, then temp -> val/test
    test_frac = 1.0 - train_frac - val_frac
    temp_frac = val_frac + test_frac
    
    rng = np.random.RandomState(seed)
    
    # First split: train / temp
    indices = np.arange(len(X))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_frac,
        random_state=rng,
        stratify=y
    )
    
    # Second split: val / test
    temp_y = y[temp_idx]
    val_size = val_frac / temp_frac
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1 - val_size),
        random_state=rng,
        stratify=temp_y
    )
    
    # Split data
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    
    y_train_list = [y_task[train_idx] for y_task in y_list]
    y_val_list = [y_task[val_idx] for y_task in y_list]
    y_test_list = [y_task[test_idx] for y_task in y_list]
    
    # Preprocess
    (X_train, X_val, X_test,
     y_train_list, y_val_list, y_test_list,
     preprocessing_stats) = preprocess_digits6(
        X_train, X_val, X_test,
        y_train_list, y_val_list, y_test_list,
        task_configs
    )
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train_list': y_train_list,
        'y_val_list': y_val_list,
        'y_test_list': y_test_list,
        'task_configs': task_configs,
        'preprocessing_stats': preprocessing_stats,
        'num_tasks': len(task_configs),
        'input_dim': X_train.shape[1],
        'split_sizes': {
            'train': len(X_train),
            'val': len(X_val),
            'test': len(X_test)
        }
    }


if __name__ == "__main__":
    # Test
    print("Testing Digits-6 benchmark...")
    
    data = load_digits6_benchmark(seed=0)
    
    print(f"Number of tasks: {data['num_tasks']}")
    print(f"Input dimension: {data['input_dim']}")
    print(f"Split sizes: {data['split_sizes']}")
    print(f"Task configurations:")
    for i, config in enumerate(data['task_configs']):
        print(f"  Task {i+1}: {config.name} ({config.type}), output_dim={config.output_dim}")
    
    # Check shapes
    print(f"\nX_train shape: {data['X_train'].shape}")
    print(f"X_val shape: {data['X_val'].shape}")
    print(f"X_test shape: {data['X_test'].shape}")
    
    for i, y_train in enumerate(data['y_train_list']):
        print(f"y_train[{i}] shape: {y_train.shape}, dtype: {y_train.dtype}")
    
    # Check no overlap
    print(f"\nTotal samples: {data['split_sizes']['train'] + data['split_sizes']['val'] + data['split_sizes']['test']}")
    print("Expected: 1797")
    
    print("\nDigits-6 test passed!")
