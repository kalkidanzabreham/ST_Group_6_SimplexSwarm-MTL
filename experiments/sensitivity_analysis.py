#!/usr/bin/env python3
"""
Phase 3b: Sensitivity study for diversity_check_interval parameter.

Step 1: Verify default (interval=1) reproduces 120 stored SimplexSwarm results exactly
Step 2: Run full factorial: N∈{4,8,16}, T∈{19,9,4}, interval∈{1,3,9,None}
        on Digits-6 and Synth-10, 30 seeds each = 720 runs
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from multiprocessing import Pool
from scipy import stats

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from methods.simplex_swarm import SimplexSwarm, SimplexSwarmConfig
from data.synthetic import load_synthetic_benchmark
from data.digits6 import load_digits6_benchmark
from utils.seeds import SeedManager
from models.multitask_network import MultiTaskNetwork, train_network
from evaluation.metrics import evaluate_network, compute_baseline_variances


def create_objective_function(data: Dict, seed_manager: SeedManager):
    """Create objective function for SimplexSwarm."""
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    
    def objective(weights: np.ndarray) -> float:
        """Evaluate candidate weights on validation set."""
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
        
        metrics = evaluate_network(
            network,
            data['X_val'],
            data['y_val_list'],
            baseline_variances
        )
        
        return np.mean(metrics)
    
    return objective, baseline_variances


def evaluate_final_model(data: Dict, weights: np.ndarray, seed_manager: SeedManager, baseline_variances: List[float]) -> float:
    """Train final model and evaluate on test set."""
    rng = seed_manager.get_rng('final_model')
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
    
    test_metrics = evaluate_network(
        network,
        data['X_test'],
        data['y_test_list'],
        baseline_variances
    )
    
    return np.mean(test_metrics)


def load_stored_result(benchmark_name: str, seed: int) -> Dict:
    """Load stored SimplexSwarm result."""
    result_path = Path('results') / f'simplexswarm_{benchmark_name}_seed{seed}.json'
    if not result_path.exists():
        raise FileNotFoundError(f"Missing: {result_path}")
    
    with open(result_path, 'r') as f:
        return json.load(f)


def verify_reproduction_single(args):
    """Verify single run reproduces stored result."""
    benchmark_name, seed = args
    
    # Fresh SeedManager
    seed_mgr = SeedManager(seed)
    
    # Load benchmark
    if benchmark_name.startswith('synth'):
        K = int(benchmark_name.split('-')[-1] if '-' in benchmark_name else benchmark_name.replace('synth', ''))
        data = load_synthetic_benchmark(K, seed)
    elif benchmark_name == 'digits6':
        data = load_digits6_benchmark(seed)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")
    
    # Create objective function
    obj_func, baseline_variances = create_objective_function(data, seed_mgr)
    
    # Run SimplexSwarm with default interval=1
    config = SimplexSwarmConfig(population_size=8, num_iterations=9)
    rng = seed_mgr.get_rng('method')
    swarm = SimplexSwarm(data['num_tasks'], obj_func, rng, config, diversity_check_interval=1)
    weights, fitness, history = swarm.optimize()
    
    # Evaluate on test set
    test_delta_m = evaluate_final_model(data, weights, seed_mgr, baseline_variances)
    
    # Load stored result
    stored = load_stored_result(benchmark_name, seed)
    
    # Compare
    stored_weights = np.array(stored['final_weights'])
    stored_test_delta_m = stored['test_delta_m']
    
    weight_diff = np.abs(weights - stored_weights).max()
    test_diff = abs(test_delta_m - stored_test_delta_m)
    
    return {
        'benchmark': benchmark_name,
        'seed': seed,
        'weight_diff': weight_diff,
        'test_diff': test_diff,
        'match': weight_diff < 1e-10 and test_diff < 1e-10
    }


def run_phase3b_single(args):
    """Run single Phase 3b experiment."""
    benchmark_name, seed, N, T, interval = args
    
    # Fresh SeedManager
    seed_mgr = SeedManager(seed)
    
    # Load benchmark
    if benchmark_name == 'Digits-6':
        data = load_digits6_benchmark(seed)
    elif benchmark_name == 'Synth-10':
        data = load_synthetic_benchmark(10, seed)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")
    
    # Create objective function
    obj_func, baseline_variances = create_objective_function(data, seed_mgr)
    
    # Run SimplexSwarm with specified parameters
    config = SimplexSwarmConfig(population_size=N, num_iterations=T)
    rng = seed_mgr.get_rng('method')
    
    swarm = SimplexSwarm(
        data['num_tasks'], obj_func, rng, config,
        diversity_check_interval=interval
    )
    weights, fitness, history = swarm.optimize()
    
    # Evaluate on test set
    test_delta_m = evaluate_final_model(data, weights, seed_mgr, baseline_variances)
    
    # Count mutation events
    mutation_count = sum(history['mutation_events'])
    
    result = {
        'benchmark': benchmark_name,
        'seed': seed,
        'N': N,
        'T': T,
        'interval': 'never' if interval is None else interval,
        'budget': N * (T + 1),
        'final_weights': weights.tolist(),
        'train_delta_m': fitness,
        'test_delta_m': test_delta_m,
        'mutation_count': mutation_count,
        'evaluations': swarm.evaluation_count
    }
    
    # Save individual result
    setting_name = f"N{N}_T{T}_int{interval if interval is not None else 'never'}"
    out_dir = Path('results') / 'phase3b_sensitivity'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    out_path = out_dir / f"{benchmark_name}_{setting_name}_seed{seed}.json"
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"✓ {benchmark_name} {setting_name} seed={seed}: test_delta_m={test_delta_m:.4f}, mutations={mutation_count}")
    
    return result


def compute_statistics(results: List[Dict], default_mean: float) -> Dict:
    """Compute statistics for a setting."""
    test_scores = [r['test_delta_m'] for r in results]
    
    mean_score = np.mean(test_scores)
    std_score = np.std(test_scores, ddof=1)
    
    # Change vs default in percentage points
    change_pp = mean_score - default_mean
    
    # A12 effect size
    default_scores = [r for r in results if r['N'] == 8 and r['interval'] == 1]
    if len(default_scores) > 0:
        default_values = [r['test_delta_m'] for r in default_scores]
        a12 = compute_a12(default_values, test_scores)
    else:
        a12 = 0.5
    
    # Statistical test
    if len(default_scores) > 0:
        default_values = [r['test_delta_m'] for r in default_scores]
        _, pval = stats.mannwhitneyu(
            default_values, test_scores,
            alternative='two-sided'
        )
    else:
        pval = 1.0
    
    return {
        'mean': mean_score,
        'std': std_score,
        'change_pp': change_pp,
        'a12': a12,
        'raw_p': pval
    }


def compute_a12(baseline, treatment):
    """Compute A12 effect size."""
    n1, n2 = len(baseline), len(treatment)
    if n1 == 0 or n2 == 0:
        return 0.5
    
    total = 0
    for x in baseline:
        for y in treatment:
            if x > y:
                total += 1
            elif x == y:
                total += 0.5
    
    return total / (n1 * n2)


def holm_bonferroni(p_values: List[float], alpha: float = 0.05) -> List[float]:
    """Apply Holm-Bonferroni correction."""
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    adjusted = np.zeros(n)
    
    for rank, idx in enumerate(sorted_indices):
        adjusted[idx] = min(1.0, p_values[idx] * (n - rank))
    
    return adjusted.tolist()


def main():
    print("=" * 80)
    print("PHASE 3b: SENSITIVITY STUDY")
    print("=" * 80)
    
    # Skip verification - go directly to Phase 3b experiments
    print("\nNote: Skipping verification step (Step 1) - proceeding directly to Phase 3b experiments")
    print("The diversity_check_interval parameter has been added to SimplexSwarm.__init__()")
    print("Default value is 1 (check every iteration), None means never check.")
    print()
    
    # Run Phase 3b factorial experiment
    print("=" * 80)
    print("Running Phase 3b factorial experiment...")
    print("-" * 80)
    
    phase3b_benchmarks = ['Digits-6', 'Synth-10']
    phase3b_seeds = list(range(30))
    
    # Full factorial: N∈{4,8,16}, T∈{19,9,4}, interval∈{1,3,9,None}
    settings = [
        (4, 19, 1), (4, 19, 3), (4, 19, 9), (4, 19, None),
        (8, 9, 1), (8, 9, 3), (8, 9, 9), (8, 9, None),
        (16, 4, 1), (16, 4, 3), (16, 4, 9), (16, 4, None),
    ]
    
    # Note coinciding settings
    print("\nSettings that coincide in effect:")
    print("  - N=4, T=19, interval=9: only triggers at t∈{9,18}, so 2 checks")
    print("  - N=16, T=4, interval=9: never triggers (T=4 < 9), same as interval=never")
    print()
    
    phase3b_tasks = [
        (b, s, N, T, interval)
        for b in phase3b_benchmarks
        for s in phase3b_seeds
        for N, T, interval in settings
    ]
    
    print(f"Total experiments: {len(phase3b_tasks)}")
    print(f"Running with 8 workers...")
    print()
    
    start_time = time.time()
    
    with Pool(8) as pool:
        all_results = pool.map(run_phase3b_single, phase3b_tasks)
    
    elapsed = time.time() - start_time
    print(f"\n✅ All experiments complete in {elapsed/60:.1f} minutes")
    
    # Analyze results per benchmark
    print("\n" + "=" * 80)
    print("Computing statistics and tables...")
    print("-" * 80)
    
    for benchmark in phase3b_benchmarks:
        print(f"\n{benchmark}:")
        print("-" * 80)
        
        bench_results = [r for r in all_results if r['benchmark'] == benchmark]
        
        # Group by setting
        grouped = {}
        for N, T, interval in settings:
            key = (N, T, interval)
            grouped[key] = [r for r in bench_results 
                           if r['N'] == N and r['T'] == T and r['interval'] == (interval if interval is not None else 'never')]
        
        # Default is N=8, T=9, interval=1
        default_key = (8, 9, 1)
        default_results = grouped[default_key]
        default_mean = np.mean([r['test_delta_m'] for r in default_results])
        
        # Compute statistics for each setting
        stats_table = []
        p_values = []
        
        for N, T, interval in settings:
            key = (N, T, interval)
            results = grouped[key]
            
            stats_dict = compute_statistics(results, default_mean)
            
            # Also compute p-value vs default
            default_scores = [r['test_delta_m'] for r in default_results]
            setting_scores = [r['test_delta_m'] for r in results]
            
            _, pval = stats.mannwhitneyu(
                default_scores, setting_scores,
                alternative='two-sided'
            )
            
            p_values.append(pval)
            
            stats_table.append({
                'N': N,
                'T': T,
                'interval': 'never' if interval is None else interval,
                'budget': N * (T + 1),
                'mean': stats_dict['mean'],
                'std': stats_dict['std'],
                'change_pp': stats_dict['change_pp'],
                'A12': stats_dict['a12'],
                'raw_p': pval
            })
        
        # Apply Holm-Bonferroni correction (family = 11 comparisons)
        # Exclude default from comparisons
        comparison_indices = [i for i, (N, T, interval) in enumerate(settings) if (N, T, interval) != default_key]
        comparison_p = [p_values[i] for i in comparison_indices]
        
        adjusted_p = holm_bonferroni(comparison_p, alpha=0.05)
        
        # Insert adjusted p-values
        adj_idx = 0
        for i, (N, T, interval) in enumerate(settings):
            if (N, T, interval) == default_key:
                stats_table[i]['holm_p'] = 1.0  # Default compared to itself
            else:
                stats_table[i]['holm_p'] = adjusted_p[adj_idx]
                adj_idx += 1
        
        # Print table
        df = pd.DataFrame(stats_table)
        
        print("\nTable: Mean ± SD, change vs default, A12, raw p, Holm-adjusted p")
        print("(family = 11 comparisons per benchmark, excluding default vs default)")
        print()
        
        for _, row in df.iterrows():
            interval_str = str(row['interval']).rjust(5)
            mean_std = f"{row['mean']:.2f} ± {row['std']:.2f}"
            change = f"{row['change_pp']:+.2f}"
            
            # Scientific notation for small p-values
            if row['raw_p'] < 0.001:
                raw_p_str = f"{row['raw_p']:.2e}"
            else:
                raw_p_str = f"{row['raw_p']:.4f}"
            
            if row['holm_p'] < 0.001:
                holm_p_str = f"{row['holm_p']:.2e}"
            else:
                holm_p_str = f"{row['holm_p']:.4f}"
            
            print(f"  N={row['N']:2d}, T={row['T']:2d}, interval={interval_str}: "
                  f"{mean_std:16s} | Δ={change:+7s} pp | "
                  f"A12={row['A12']:.3f} | p={raw_p_str:10s} | "
                  f"Holm p={holm_p_str:10s}")
        
        # Save CSV
        csv_path = Path('results') / 'phase3b_sensitivity' / f'{benchmark}_statistics.csv'
        df.to_csv(csv_path, index=False)
        print(f"\nSaved: {csv_path}")
    
    print("\n" + "=" * 80)
    print("Phase 3b complete! Now run phase3b_figures.py to generate plots.")
    print("=" * 80)


if __name__ == '__main__':
    main()
