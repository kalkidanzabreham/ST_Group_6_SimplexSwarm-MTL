"""
Seed management utilities for reproducible experiments.

This module provides deterministic seed handling across all components
to ensure complete reproducibility.
"""

import numpy as np


def get_initialization_seed(benchmark_seed: int) -> int:
    """
    Compute initialization seed from benchmark seed.
    
    Formula: initialization_seed = 1000 * benchmark_seed + 7
    
    Args:
        benchmark_seed: Primary seed for the benchmark run (0-29)
        
    Returns:
        Initialization seed for model and optimizer
    """
    return 1000 * benchmark_seed + 7


def get_data_split_seed(benchmark_seed: int) -> int:
    """
    Get seed for data splitting.
    
    Args:
        benchmark_seed: Primary seed for the benchmark run (0-29)
        
    Returns:
        Seed for train/val/test split
    """
    return benchmark_seed


def get_synthetic_data_seed(benchmark_seed: int) -> int:
    """
    Get seed for synthetic data generation (inputs and noise).
    
    Args:
        benchmark_seed: Primary seed for the benchmark run (0-29)
        
    Returns:
        Seed for sampling x and noise
    """
    return benchmark_seed


def get_task_structure_seed() -> int:
    """
    Get fixed seed for synthetic task structure.
    
    The task structure (matrices A, c_k, q_k, scales s_k, noise levels sigma_k)
    is fixed across all seeds within a benchmark configuration.
    
    Returns:
        Fixed seed = 42
    """
    return 42


def create_rng(seed: int) -> np.random.Generator:
    """
    Create an isolated random number generator.
    
    Args:
        seed: Random seed
        
    Returns:
        NumPy random generator with isolated state
    """
    return np.random.default_rng(seed)


def get_method_seed(benchmark_seed: int, method_name: str) -> int:
    """
    Get deterministic seed for a specific method.
    
    This prevents accidental random state reuse between methods
    while maintaining reproducibility.
    
    Args:
        benchmark_seed: Primary seed for the benchmark run
        method_name: Name of the method (e.g., 'simplexswarm', 'random_search')
        
    Returns:
        Method-specific seed
    """
    # Simple hash of method name to integer
    name_hash = sum(ord(c) for c in method_name)
    return benchmark_seed * 10000 + name_hash


class SeedManager:
    """
    Centralized seed management for a single experiment run.
    
    Provides isolated random generators for different components
    to prevent accidental state sharing.
    
    CRITICAL: Separates candidate-model RNG from final-model RNG
    to ensure fair comparison across methods.
    """
    
    def __init__(self, benchmark_seed: int):
        """
        Initialize seed manager.
        
        Args:
            benchmark_seed: Primary seed for this benchmark run (0-29)
        """
        self.benchmark_seed = benchmark_seed
        self.initialization_seed = get_initialization_seed(benchmark_seed)
        self.data_split_seed = get_data_split_seed(benchmark_seed)
        self.synthetic_data_seed = get_synthetic_data_seed(benchmark_seed)
        self.task_structure_seed = get_task_structure_seed()
        
        # Separate seeds for candidate vs final models
        self.candidate_model_seed = self.initialization_seed + 1000
        self.final_model_seed = self.initialization_seed
        
        # Create isolated RNGs
        self._rng_cache = {}
        
        # Track candidate evaluation count for diagnostics
        self._candidate_eval_count = 0
    
    def get_rng(self, component: str) -> np.random.Generator:
        """
        Get isolated RNG for a specific component.
        
        Args:
            component: Component name (e.g., 'data_split', 'model_init', 'candidate_model', 'search')
            
        Returns:
            Isolated random generator
        """
        if component not in self._rng_cache:
            if component == 'data_split':
                seed = self.data_split_seed
            elif component == 'model_init' or component == 'final_model':
                # Final model initialization - shared across all methods
                seed = self.final_model_seed
            elif component == 'candidate_model':
                # Candidate model initialization - fixed for all candidates
                # This implements "common random numbers" for fair comparison
                seed = self.candidate_model_seed
            elif component == 'synthetic_data':
                seed = self.synthetic_data_seed
            elif component == 'task_structure':
                seed = self.task_structure_seed
            else:
                # Method-specific seed for search algorithms
                seed = get_method_seed(self.benchmark_seed, component)
            
            self._rng_cache[component] = create_rng(seed)
        
        return self._rng_cache[component]
    
    def get_fresh_candidate_rng(self) -> np.random.Generator:
        """
        Get a fresh RNG for candidate model evaluation.
        
        Uses fixed seed so all candidates get identical initialization.
        This ensures candidate objectives are deterministic and comparable.
        
        Returns:
            Fresh RNG at initial state
        """
        self._candidate_eval_count += 1
        return create_rng(self.candidate_model_seed)
    
    def get_candidate_eval_count(self) -> int:
        """Get number of candidate evaluations (for diagnostics)."""
        return self._candidate_eval_count
    
    def __repr__(self) -> str:
        return (f"SeedManager(benchmark_seed={self.benchmark_seed}, "
                f"final_seed={self.final_model_seed}, "
                f"candidate_seed={self.candidate_model_seed})")
