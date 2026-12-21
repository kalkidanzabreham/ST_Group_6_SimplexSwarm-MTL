#!/usr/bin/env python3
"""
Task E: CONVERGENCE RE-RUN

Re-run SimplexSwarm, Random, TPE with per-evaluation logging:
- 4 benchmarks × 30 seeds × 3 methods = 360 runs
- Generate consolidated CSV with per-eval data
- Assert test_delta_m equals stored CSV

Print raw output only. Assert n > 0.
"""

import sys
sys.path.append('.')

import os
os.environ['OMP_NUM_THREADS'] = '1'

import json
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool

print("=" * 80)
print("TASK E: CONVERGENCE RE-RUN")
print("=" * 80)
print()

# ============================================================================
# Worker function
# ============================================================================

def run_convergence_single(args):
    """Run single convergence experiment with per-eval logging."""
    
    benchmark, seed, method = args
    
    # Import inside worker
    from src.experiments.runner import load_benchmark, train_single_task_references
    from src.evaluation.metrics import compute_multitask_gain, compute_baseline_variances, evaluate_network
    from src.models.multitask_network import MultiTaskNetwork, train_network
    from src.utils.seeds import SeedManager
    from src.methods.simplex_swarm import SimplexSwarm, SimplexSwarmConfig
    from src.methods.random_search import run_random_search
    from src.methods.tpe import run_tpe
    
    # Map benchmark names
    bench_map = {'digits6': 'digits6', 'synth5': 'synth5', 'synth10': 'synth10', 'synth20': 'synth20'}
    loader_name = bench_map[benchmark]
    
    # Load benchmark
    data = load_benchmark(loader_name, seed)
    seed_mgr = SeedManager(seed)
    
    # Train single-task references
    single_task_metrics = train_single_task_references(data, seed_mgr)
    
    # Create objective function
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    
    eval_history = []  # Store per-evaluation data
    
    def objective_with_logging(weights: np.ndarray) -> float:
        rng = seed_mgr.get_fresh_candidate_rng()
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        train_network(network, data['X_train'], data['y_train_list'], weights, num_steps=50, lr=0.02)
        val_metrics = evaluate_network(network, data['X_val'], data['y_val_list'], baseline_variances)
        fitness = np.mean(val_metrics)
        
        # Log this evaluation
        eval_history.append({
            'eval_idx': len(eval_history),
            'weights': weights.copy(),
            'val_fitness': fitness
        })
        
        return fitness
    
    # Run method
    config = SimplexSwarmConfig()
    
    if method == 'simplexswarm':
        optimizer = SimplexSwarm(data['num_tasks'], objective_with_logging, 
                                seed_mgr.get_rng('simplexswarm'), config,
                                use_inertia_decay=True)
        weights, val_fitness, history = optimizer.optimize()
    elif method == 'random':
        weights, val_fitness, history = run_random_search(
            data['num_tasks'], objective_with_logging,
            seed_mgr.get_rng('random'), num_evaluations=80)
    elif method == 'tpe':
        weights, val_fitness, history = run_tpe(
            data['num_tasks'], objective_with_logging,
            seed_mgr.get_rng('tpe'), num_evaluations=80)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Train final model
    rng_final = seed_mgr.get_rng('final_model')
    final_network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng_final)
    train_network(final_network, data['X_train'], data['y_train_list'], weights, num_steps=50, lr=0.02)
    
    # Evaluate on test set
    test_metrics = evaluate_network(final_network, data['X_test'], data['y_test_list'], baseline_variances)
    delta_m = compute_multitask_gain(test_metrics, single_task_metrics)
    
    # Compute best-so-far trajectory
    best_so_far = []
    current_best = float('inf')
    for eval_data in eval_history:
        current_best = min(current_best, eval_data['val_fitness'])
        best_so_far.append(current_best)
    
    return {
        'benchmark': benchmark,
        'seed': seed,
        'method': method,
        'final_weights': weights.tolist(),
        'final_val_fitness_returned': val_fitness,
        'test_delta_m': delta_m,
        'eval_history': eval_history,
        'best_so_far': best_so_far
    }

# ============================================================================
# Run all experiments
# ============================================================================

benchmarks = ['digits6', 'synth5', 'synth10', 'synth20']
seeds = list(range(30))
methods = ['simplexswarm', 'random', 'tpe']

tasks = [(b, s, m) for b in benchmarks for s in seeds for m in methods]

print(f"Total tasks: {len(tasks)} = 4 benchmarks × 30 seeds × 3 methods")
print(f"Running with 8 workers...")
print()

with Pool(8) as pool:
    results = pool.map(run_convergence_single, tasks)

print("All experiments completed.")
print()

# ============================================================================
# Create consolidated CSV
# ============================================================================

print("=" * 80)
print("CREATING CONSOLIDATED CSV")
print("=" * 80)
print()

rows = []
for result in results:
    benchmark = result['benchmark']
    seed = result['seed']
    method = result['method']
    test_delta_m = result['test_delta_m']
    final_val_fitness = result['final_val_fitness_returned']
    
    for i, eval_data in enumerate(result['eval_history']):
        rows.append({
            'benchmark': benchmark,
            'seed': seed,
            'method': method,
            'eval_idx': i,
            'val_fitness': eval_data['val_fitness'],
            'best_so_far': result['best_so_far'][i],
            'final_val_fitness_returned': final_val_fitness,
            'test_delta_m': test_delta_m
        })

df = pd.DataFrame(rows)

output_file = 'results/convergence/convergence_per_eval.csv'
df.to_csv(output_file, index=False)

print(f"Saved: {output_file}")
print(f"Total rows: {len(df)}")
print()

# ============================================================================
# Verify test_delta_m against stored CSV
# ============================================================================

print("=" * 80)
print("VERIFICATION: test_delta_m vs Stored CSV")
print("=" * 80)
print()

stored_csv = pd.read_csv('results/final/processed/all_results.csv')

diffs = []

for result in results:
    benchmark = result['benchmark']
    seed = result['seed']
    method = result['method']
    our_delta_m = result['test_delta_m']
    
    # Find stored result
    stored_row = stored_csv[
        (stored_csv['benchmark'] == benchmark) &
        (stored_csv['method'] == method) &
        (stored_csv['seed'] == seed)
    ]
    
    if len(stored_row) == 0:
        print(f"WARNING: No stored result for {benchmark} {method} seed {seed}")
        continue
    
    stored_delta_m = stored_row.iloc[0]['delta_m']
    diff = abs(stored_delta_m - our_delta_m)
    diffs.append(diff)

n_compared = len(diffs)

print(f"Results compared: {n_compared}")
assert n_compared > 0, "No comparisons performed"

print(f"Max difference: {max(diffs):.15e}")
print(f"Mean difference: {np.mean(diffs):.15e}")
print()

if max(diffs) > 1e-10:
    print("*** ASSERTION FAILURE ***")
    print(f"Max diff = {max(diffs):.15e} (expected < 1e-10)")
    sys.exit(1)
else:
    print("✓ ASSERTION PASSED: test_delta_m matches stored results")
    print()

# ============================================================================
# Print summary statistics
# ============================================================================

print("=" * 80)
print("SUMMARY: Mean best_so_far at eval 80 and final_val_fitness_returned")
print("=" * 80)
print()

for benchmark in benchmarks:
    print(f"{benchmark}:")
    
    for method in methods:
        # Get eval 79 (0-indexed, so eval 80 is at index 79)
        eval_79_data = df[(df['benchmark'] == benchmark) & 
                          (df['method'] == method) & 
                          (df['eval_idx'] == 79)]
        
        mean_best_so_far = eval_79_data['best_so_far'].mean()
        mean_final_returned = eval_79_data['final_val_fitness_returned'].mean()
        n = len(eval_79_data)
        
        print(f"  {method:>12}: best_so_far@80={mean_best_so_far:.6f}, "
              f"final_returned={mean_final_returned:.6f}, n={n}")
    
    print()

print("=" * 80)
print("END OF TASK E")
print("=" * 80)
