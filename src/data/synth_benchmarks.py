"""
Synthetic benchmark generation for varying numbers of tasks.

Uses the SAME generator as existing Synth-5/10/20 to ensure consistency.
"""
import numpy as np
from typing import Dict, List, Tuple
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.multitask_network import TaskConfig
from src.data.synthetic import load_synthetic_benchmark as load_original_synthetic


def load_synthetic_benchmark_extended(benchmark_name: str, seed: int) -> Dict:
    """
    Load a synthetic benchmark by name, supporting K=2,4,5,8,10,20,50.
    
    Uses the SAME generator as the original Synth-5/10/20/50 for consistency.
    
    Args:
        benchmark_name: One of 'synth2', 'synth4', 'synth5', 'synth8', 'synth10', 'synth20', 'synth50'
        seed: Random seed
        
    Returns:
        Benchmark data dictionary
    """
    name_to_num_tasks = {
        'synth2': 2,
        'synth4': 4,
        'synth5': 5,
        'synth8': 8,
        'synth10': 10,
        'synth20': 20,
        'synth50': 50
    }
    
    if benchmark_name not in name_to_num_tasks:
        raise ValueError(f"Unknown benchmark: {benchmark_name}. Must be one of {list(name_to_num_tasks.keys())}")
    
    num_tasks = name_to_num_tasks[benchmark_name]
    
    # Use the original generator for consistency
    return load_original_synthetic(num_tasks, seed)


if __name__ == "__main__":
    # Test all synthetic benchmarks
    print("Testing synthetic benchmarks (using original generator)...")
    
    for name in ['synth2', 'synth4', 'synth5', 'synth8', 'synth10', 'synth20']:
        data = load_synthetic_benchmark_extended(name, seed=0)
        print(f"\n{name}:")
        print(f"  Tasks: {data['num_tasks']}")
        print(f"  Input dim: {data['input_dim']}")
        print(f"  Train samples: {len(data['X_train'])}")
        print(f"  Val samples: {len(data['X_val'])}")
        print(f"  Test samples: {len(data['X_test'])}")
        print(f"  Train targets shape: {len(data['y_train_list'])} × {len(data['y_train_list'][0])}")
