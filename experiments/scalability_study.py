#!/usr/bin/env python3
"""
Phase B7: Scalability study K=50,100
Reduced scope - K=50 (30 seeds), K=100 (10 seeds)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys
sys.path.append('.')
import numpy as np
import pandas as pd
import time
from pathlib import Path
from multiprocessing import Pool
import json

from src.data.synthetic import load_synthetic_benchmark
from src.models.multitask_network import MultiTaskNetwork, train_network, TaskConfig
from src.evaluation.metrics import evaluate_network, compute_multitask_gain, compute_baseline_variances
from src.utils.seeds import SeedManager
from src.methods.equal_weights import get_equal_weights
from src.methods.random_search import run_random_search
from src.methods.tpe import run_tpe
from src.methods.simplex_swarm import run_simplexswarm
from src.methods.uncertainty_weighting import train_with_uncertainty_weighting
from src.methods.gradnorm import train_with_gradnorm
from src.methods.mgda_ub import train_with_mgda


def load_large_synthetic_benchmark(K, seed):
    """Load synthetic benchmark for large K."""
    return load_synthetic_benchmark(K, seed)


def train_single_task_references_large(data, seed_manager):
    """Train single-task references for large K."""
    K = data['num_tasks']
    input_dim = data['input_dim']
    hidden_dim = 24
    
    single_task_metrics = []
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    
    for k in range(K):
        rng = seed_manager.get_rng(f'single_task_{k}')
        network = MultiTaskNetwork(input_dim, hidden_dim, [data['task_configs'][k]], rng)
        train_network(network, data['X_train'], [data['y_train_list'][k]], np.array([1.0]), num_steps=50, lr=0.02)
        metrics = evaluate_network(network, data['X_test'], [data['y_test_list'][k]], [baseline_variances[k]] if baseline_variances[k] is not None else None)
        single_task_metrics.append(metrics[0])
    
    return single_task_metrics


def create_objective_function_large(data, seed_manager):
    """Create objective for large K."""
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    
    def objective(weights):
        rng = seed_manager.get_fresh_candidate_rng()
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        train_network(network, data['X_train'], data['y_train_list'], weights, num_steps=50, lr=0.02)
        val_metrics = evaluate_network(network, data['X_val'], data['y_val_list'], baseline_variances)
        return np.mean(val_metrics)
    
    return objective


def run_scalability_experiment(args):
    """Run single scalability experiment."""
    K, seed, method = args
    
    result_file = Path(f'results/raw_logs/phase_b7/synth{K}_seed{seed:02d}_{method}.json')
    if result_file.exists():
        return None
    
    try:
        t_start = time.time()
        
        # Load data
        t0 = time.time()
        data = load_large_synthetic_benchmark(K, seed)
        t_data = time.time() - t0
        
        seed_manager = SeedManager(seed)
        
        # Train single-task references
        t0 = time.time()
        single_task_metrics = train_single_task_references_large(data, seed_manager)
        t_refs = time.time() - t0
        
        # Run method
        t0 = time.time()
        if method == 'equal':
            weights = get_equal_weights(K)
            metadata = {'num_evaluations': 1}
        elif method == 'random':
            objective = create_objective_function_large(data, seed_manager)
            rng = seed_manager.get_rng('random')
            weights, _, history = run_random_search(K, objective, rng, num_evaluations=80)
            metadata = {'num_evaluations': 80}
        elif method == 'tpe':
            objective = create_objective_function_large(data, seed_manager)
            rng = seed_manager.get_rng('tpe')
            weights, _, history = run_tpe(K, objective, rng, num_evaluations=80)
            metadata = {'num_evaluations': 80}
        elif method == 'simplexswarm':
            objective = create_objective_function_large(data, seed_manager)
            rng = seed_manager.get_rng('simplexswarm')
            weights, _, history = run_simplexswarm(K, objective, rng)
            metadata = {'num_evaluations': 80}
        elif method == 'uncertainty':
            rng = seed_manager.get_rng('uncertainty_baseline')
            network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
            result = train_with_uncertainty_weighting(network, data['X_train'], data['y_train_list'])
            weights = result['weights']
            metadata = {'num_evaluations': 1}
        elif method == 'gradnorm':
            rng = seed_manager.get_rng('gradnorm_baseline')
            network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
            result = train_with_gradnorm(network, data['X_train'], data['y_train_list'])
            weights = result['weights']
            metadata = {'num_evaluations': 1}
        elif method == 'mgda':
            rng = seed_manager.get_rng('mgda_baseline')
            network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
            result = train_with_mgda(network, data['X_train'], data['y_train_list'])
            weights = result['weights']
            metadata = {'num_evaluations': 1}
        t_method = time.time() - t0
        
        # Train final model
        t0 = time.time()
        rng = seed_manager.get_rng('final_model')
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        train_network(network, data['X_train'], data['y_train_list'], weights, num_steps=50, lr=0.02)
        
        baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
        val_metrics = evaluate_network(network, data['X_val'], data['y_val_list'], baseline_variances)
        test_metrics = evaluate_network(network, data['X_test'], data['y_test_list'], baseline_variances)
        delta_m = compute_multitask_gain(test_metrics, single_task_metrics)
        t_final = time.time() - t0
        
        t_total = time.time() - t_start
        
        result = {
            'benchmark': f'synth{K}',
            'K': K,
            'seed': seed,
            'method': method,
            'test_delta_m': float(delta_m),
            'task_weights': weights.tolist(),
            'num_evaluations': metadata['num_evaluations'],
            'time_total': t_total,
            'time_data': t_data,
            'time_refs': t_refs,
            'time_method': t_method,
            'time_final': t_final
        }
        
        # Save
        result_file.parent.mkdir(parents=True, exist_ok=True)
        temp_file = result_file.with_suffix('.tmp')
        with open(temp_file, 'w') as f:
            json.dump(result, f)
        temp_file.rename(result_file)
        
        print(f"✓ synth{K} seed{seed:02d} {method:12s} | Δm={delta_m:6.2f}% | t={t_total:5.1f}s")
        return result
        
    except Exception as e:
        print(f"✗ ERROR synth{K} seed{seed:02d} {method}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    start_time = time.time()
    
    print("="*80)
    print("PHASE B7: SCALABILITY STUDY (REDUCED)")
    print("="*80)
    print("K=50: 30 seeds, 7 methods ONLY")
    print("K=100: SKIPPED due to time constraints")
    print()
    
    methods = ['equal', 'uncertainty', 'gradnorm', 'mgda', 'random', 'tpe', 'simplexswarm']
    
    # K=50: 30 seeds ONLY
    all_jobs = [(50, seed, method) for seed in range(30) for method in methods]
    
    print(f"Total jobs: {len(all_jobs)} (K=50 only)")
    
    existing = sum(1 for j in all_jobs if Path(f'results/raw_logs/phase_b7/synth{j[0]}_seed{j[1]:02d}_{j[2]}.json').exists())
    print(f"Existing: {existing}, New: {len(all_jobs) - existing}")
    print()
    
    with Pool(processes=8) as pool:
        results = pool.map(run_scalability_experiment, all_jobs)
    
    elapsed = time.time() - start_time
    results = [r for r in results if r is not None]
    
    print()
    print("="*80)
    print(f"B7 COMPLETE: {len(results)} runs in {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print("="*80)


if __name__ == '__main__':
    main()
