"""
Experiment runner with multiprocessing and checkpointing.
"""

import numpy as np
import pandas as pd
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import sys
sys.path.append('../..')

from src.data.digits6 import load_digits6_benchmark
from src.data.synthetic import load_synthetic_benchmark
from src.models.multitask_network import MultiTaskNetwork, train_network
from src.evaluation.metrics import evaluate_network, compute_multitask_gain, compute_baseline_variances
from src.utils.seeds import SeedManager
from src.methods.equal_weights import get_equal_weights
from src.methods.random_search import run_random_search
from src.methods.tpe import run_tpe
from src.methods.simplex_swarm import run_simplexswarm
from src.methods.uncertainty_weighting import train_with_uncertainty_weighting
from src.methods.gradnorm import train_with_gradnorm
from src.methods.mgda_ub import train_with_mgda
from src.methods.pcgrad_trainer import train_network_pcgrad


def load_benchmark(benchmark_name: str, seed: int) -> Dict:
    """Load benchmark data."""
    if benchmark_name == 'digits6':
        return load_digits6_benchmark(seed)
    elif benchmark_name.startswith('synth'):
        K = int(benchmark_name.replace('synth', ''))
        return load_synthetic_benchmark(K, seed)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")


def train_single_task_references(data: Dict, seed_manager: SeedManager) -> List[float]:
    """Train single-task reference models."""
    K = data['num_tasks']
    input_dim = data['input_dim']
    hidden_dim = 24
    
    single_task_metrics = []
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    
    for k in range(K):
        # Create single-task network
        rng = seed_manager.get_rng(f'single_task_{k}')
        network = MultiTaskNetwork(input_dim, hidden_dim, [data['task_configs'][k]], rng)
        
        # Train
        train_network(
            network,
            data['X_train'],
            [data['y_train_list'][k]],
            np.array([1.0]),
            num_steps=50,
            lr=0.02
        )
        
        # Evaluate on test set
        metrics = evaluate_network(
            network,
            data['X_test'],
            [data['y_test_list'][k]],
            [baseline_variances[k]] if baseline_variances[k] is not None else None
        )
        single_task_metrics.append(metrics[0])
    
    return single_task_metrics


def create_objective_function(data: Dict, seed_manager: SeedManager):
    """
    Create objective function for search methods.
    
    CRITICAL: Uses fixed candidate-model initialization for all candidates.
    This ensures:
    1. Candidate objective is deterministic for a given weight vector
    2. All search methods use identical candidate initializations
    3. Final model initialization remains unaffected by candidate count
    """
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    
    def objective(weights: np.ndarray) -> float:
        """Evaluate candidate weights on validation set."""
        # Create and train network with FRESH candidate-model RNG
        # This ensures all candidates get identical initialization
        rng = seed_manager.get_fresh_candidate_rng()
        network = MultiTaskNetwork(
            data['input_dim'],
            24,
            data['task_configs'],
            rng
        )
        
        train_network(
            network,
            data['X_train'],
            data['y_train_list'],
            weights,
            num_steps=50,
            lr=0.02
        )
        
        # Evaluate on validation set
        val_metrics = evaluate_network(
            network,
            data['X_val'],
            data['y_val_list'],
            baseline_variances
        )
        
        # Objective: mean validation metric
        return np.mean(val_metrics)
    
    return objective


def run_method(
    method_name: str,
    data: Dict,
    seed_manager: SeedManager
) -> Tuple[np.ndarray, Dict]:
    """Run a single method and return weights and metadata."""
    K = data['num_tasks']
    
    if method_name == 'equal':
        weights = get_equal_weights(K)
        metadata = {'num_evaluations': 1}
        
    elif method_name == 'random':
        objective = create_objective_function(data, seed_manager)
        rng = seed_manager.get_rng('random')
        weights, _, history = run_random_search(K, objective, rng, num_evaluations=80)
        metadata = {'num_evaluations': 80, 'history': history}
        
    elif method_name == 'tpe':
        objective = create_objective_function(data, seed_manager)
        rng = seed_manager.get_rng('tpe')
        weights, _, history = run_tpe(K, objective, rng, num_evaluations=80)
        metadata = {'num_evaluations': 80, 'history': history}
        
    elif method_name == 'simplexswarm':
        objective = create_objective_function(data, seed_manager)
        rng = seed_manager.get_rng('simplexswarm')
        weights, _, history = run_simplexswarm(K, objective, rng)
        metadata = {'num_evaluations': 80, 'history': history}
        
    elif method_name == 'uncertainty':
        # Use separate RNG for baseline-specific training
        rng = seed_manager.get_rng('uncertainty_baseline')
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        result = train_with_uncertainty_weighting(network, data['X_train'], data['y_train_list'])
        weights = result['weights']
        metadata = {'num_evaluations': 1}
        
    elif method_name == 'gradnorm':
        # Use separate RNG for baseline-specific training
        rng = seed_manager.get_rng('gradnorm_baseline')
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        result = train_with_gradnorm(network, data['X_train'], data['y_train_list'])
        weights = result['weights']
        metadata = {'num_evaluations': 1}
        
    elif method_name == 'mgda':
        # Use separate RNG for baseline-specific training
        rng = seed_manager.get_rng('mgda_baseline')
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        result = train_with_mgda(network, data['X_train'], data['y_train_list'])
        weights = result['weights']
        metadata = {'num_evaluations': 1}
    
    elif method_name == 'pcgrad':
        # PCGrad trains the network directly with gradient surgery
        # Network initialization uses 'pcgrad', shuffling uses 'pcgrad_shuffle'
        rng = seed_manager.get_rng('pcgrad')
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        pcgrad_rng = seed_manager.get_rng('pcgrad_shuffle')
        train_network_pcgrad(network, data['X_train'], data['y_train_list'], num_steps=50, lr=0.02, rng=pcgrad_rng)
        # PCGrad uses equal weights but the TRAINED network is what matters
        weights = get_equal_weights(K)
        metadata = {'num_evaluations': 1, 'trained_network': network}
    
    else:
        raise ValueError(f"Unknown method: {method_name}")
    
    return weights, metadata


def run_single_experiment(
    benchmark_name: str,
    seed: int,
    method_name: str
) -> Dict:
    """Run single experiment: benchmark + seed + method."""
    start_time = time.time()
    
    # Load data
    data = load_benchmark(benchmark_name, seed)
    seed_manager = SeedManager(seed)
    
    # Train single-task references
    single_task_metrics = train_single_task_references(data, seed_manager)
    
    # Run method to get weights
    weights, method_metadata = run_method(method_name, data, seed_manager)
    
    # Train final multi-task model with discovered weights
    # Special case: PCGrad already trained the network
    if 'trained_network' in method_metadata:
        network = method_metadata['trained_network']
    else:
        # Use final_model RNG - this is IDENTICAL across all methods for same benchmark/seed
        rng = seed_manager.get_rng('final_model')
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        train_network(network, data['X_train'], data['y_train_list'], weights, num_steps=50, lr=0.02)
    
    # Evaluate on validation and test sets
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    val_metrics = evaluate_network(network, data['X_val'], data['y_val_list'], baseline_variances)
    test_metrics = evaluate_network(network, data['X_test'], data['y_test_list'], baseline_variances)
    
    # Compute multi-task gain
    delta_m = compute_multitask_gain(test_metrics, single_task_metrics)
    
    runtime = time.time() - start_time
    
    # Compile results
    result = {
        'benchmark': benchmark_name,
        'num_tasks': data['num_tasks'],
        'seed': seed,
        'method': method_name,
        'task_weights': weights.tolist(),
        'sum_weights': float(np.sum(weights)),
        'min_weight': float(np.min(weights)),
        'validation_metrics': val_metrics,
        'test_metrics': test_metrics,
        'single_task_metrics': single_task_metrics,
        'delta_m': float(delta_m),
        'num_evaluations': method_metadata['num_evaluations'],
        'runtime': runtime
    }
    
    return result


def result_exists(results_dir: Path, benchmark: str, seed: int, method: str) -> bool:
    """Check if result already exists."""
    result_file = results_dir / f"{benchmark}_seed{seed:02d}_{method}.json"
    return result_file.exists()


def save_result(results_dir: Path, result: Dict):
    """Save result atomically."""
    results_dir.mkdir(parents=True, exist_ok=True)
    
    benchmark = result['benchmark']
    seed = result['seed']
    method = result['method']
    
    result_file = results_dir / f"{benchmark}_seed{seed:02d}_{method}.json"
    
    # Atomic write
    temp_file = result_file.with_suffix('.tmp')
    with open(temp_file, 'w') as f:
        json.dump(result, f, indent=2)
    temp_file.rename(result_file)
    
    print(f"Saved: {benchmark}_seed{seed:02d}_{method}")


def load_all_results(results_dir: Path) -> List[Dict]:
    """Load all saved results."""
    results = []
    for result_file in results_dir.glob("*.json"):
        if not result_file.name.endswith('.tmp'):
            with open(result_file, 'r') as f:
                results.append(json.load(f))
    return results
