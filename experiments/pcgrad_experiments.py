#!/usr/bin/env python3
"""
Re-run PCGrad with SHUFFLED task order (original algorithm).

Replaces 240 archived PCGrad results that used fixed task order.

Benchmarks: Digits-6, Synth-2, 4, 5, 8, 10, 20, 50
Seeds: 0-29
Total: 8 × 30 = 240 runs
Estimated time: ~14 minutes
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys
sys.path.append('.')
import json
import time
import numpy as np
import multiprocessing as mp
from pathlib import Path

from src.models.multitask_network import MultiTaskNetwork, train_network
from src.evaluation.metrics import evaluate_network, compute_multitask_gain, compute_baseline_variances
from src.utils.seeds import SeedManager
from src.methods.pcgrad_trainer import train_network_pcgrad


BENCHMARKS = ['digits6', 'synth2', 'synth4', 'synth5', 'synth8', 'synth10', 'synth20', 'synth50']
SEEDS = list(range(30))


def load_benchmark_unified(benchmark: str, seed: int):
    """Load benchmark."""
    if benchmark == 'digits6':
        from src.data.digits6 import load_digits6_benchmark
        return load_digits6_benchmark(seed)
    elif benchmark.startswith('synth'):
        K = int(benchmark.replace('synth', ''))
        from src.data.synthetic import load_synthetic_benchmark
        return load_synthetic_benchmark(K, seed)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def train_single_task_references(data, seed_manager):
    """Train single-task reference models."""
    K = data['num_tasks']
    input_dim = data['input_dim']
    hidden_dim = 24
    
    single_task_metrics = []
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    
    for k in range(K):
        rng = seed_manager.get_rng(f'single_task_{k}')
        network = MultiTaskNetwork(input_dim, hidden_dim, [data['task_configs'][k]], rng)
        
        train_network(
            network,
            data['X_train'],
            [data['y_train_list'][k]],
            np.array([1.0]),
            num_steps=50,
            lr=0.02
        )
        
        metrics = evaluate_network(
            network,
            data['X_test'],
            [data['y_test_list'][k]],
            [baseline_variances[k]] if baseline_variances[k] is not None else None
        )
        single_task_metrics.append(metrics[0])
    
    return single_task_metrics


def run_one_pcgrad_experiment(args):
    """Run one PCGrad experiment with SHUFFLED task order."""
    benchmark, seed = args
    
    try:
        # Load data
        data = load_benchmark_unified(benchmark, seed)
        seed_manager = SeedManager(seed)
        
        # Train single-task references
        single_task_metrics = train_single_task_references(data, seed_manager)
        
        # Run PCGrad with SHUFFLED task order
        K = data['num_tasks']
        
        rng = seed_manager.get_rng('pcgrad')
        network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng)
        
        # PCGrad requires RNG for task order shuffling (original algorithm)
        pcgrad_rng = seed_manager.get_rng('pcgrad_shuffle')
        train_network_pcgrad(network, data['X_train'], data['y_train_list'], rng=pcgrad_rng)
        
        # Evaluate PCGrad network directly
        baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
        test_metrics = evaluate_network(network, data['X_test'], data['y_test_list'], baseline_variances)
        
        # Compute multi-task gain
        delta_m = compute_multitask_gain(test_metrics, single_task_metrics)
        
        # Use uniform weights for reporting
        weights = np.ones(K) / K
        
        result = {
            'method': 'pcgrad',
            'benchmark': benchmark,
            'seed': seed,
            'delta_m': float(delta_m),
            'weights': weights.tolist(),
            'test_metrics': test_metrics.tolist() if hasattr(test_metrics, 'tolist') else test_metrics,
            'single_task_metrics': single_task_metrics,
            'num_tasks': data['num_tasks'],
            'implementation_note': 'Uses SHUFFLED task order (original PCGrad algorithm)'
        }
        
        return result
        
    except Exception as e:
        print(f"Error in pcgrad/{benchmark}/seed{seed}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Re-run PCGrad experiments."""
    print("="*100)
    print("RE-RUN PCGRAD WITH SHUFFLED TASK ORDER")
    print("="*100)
    print()
    print("Replacing archived results (fixed task order) with shuffled order implementation")
    print()
    print(f"Benchmarks: {', '.join(BENCHMARKS)}")
    print(f"Seeds: 0-29 (30 per benchmark)")
    print(f"Total experiments: {len(BENCHMARKS)} × 30 = {len(BENCHMARKS) * 30}")
    print()
    
    # Create tasks
    tasks = []
    for benchmark in BENCHMARKS:
        for seed in SEEDS:
            tasks.append((benchmark, seed))
    
    print(f"Starting parallel execution with {min(8, mp.cpu_count())} workers...")
    print()
    
    # Run in parallel
    start_time = time.time()
    
    with mp.Pool(processes=min(8, mp.cpu_count())) as pool:
        results = []
        for i, result in enumerate(pool.imap_unordered(run_one_pcgrad_experiment, tasks), 1):
            if result is not None:
                results.append(result)
            if i % 20 == 0 or i == len(tasks):
                elapsed = time.time() - start_time
                rate = i / elapsed if elapsed > 0 else 0
                remaining = (len(tasks) - i) / rate if rate > 0 else 0
                print(f"Progress: {i}/{len(tasks)} ({100*i/len(tasks):.1f}%) - "
                      f"Elapsed: {elapsed/60:.1f}min - ETA: {remaining/60:.1f}min")
    
    elapsed = time.time() - start_time
    print()
    print(f"✓ All experiments completed in {elapsed/60:.1f} minutes")
    print()
    
    # Save results
    output_dir = Path('results/raw_logs/phase2_complete')
    output_dir.mkdir(exist_ok=True, parents=True)
    
    for result in results:
        filename = f"{result['method']}_{result['benchmark']}_seed{result['seed']}.json"
        with open(output_dir / filename, 'w') as f:
            json.dump(result, f, indent=2)
    
    print(f"✓ Saved {len(results)} JSON files to {output_dir}/")
    print()
    
    # Summary by benchmark
    print("Summary by benchmark:")
    for benchmark in BENCHMARKS:
        bench_results = [r for r in results if r['benchmark'] == benchmark]
        if len(bench_results) > 0:
            avg_delta_m = np.mean([r['delta_m'] for r in bench_results])
            std_delta_m = np.std([r['delta_m'] for r in bench_results])
            print(f"  {benchmark:10s}: {len(bench_results):2d} runs, "
                  f"delta_m = {avg_delta_m:6.2f}% ± {std_delta_m:5.2f}%")
    
    print()
    print("="*100)
    print("PCGRAD RE-RUN COMPLETE")
    print("="*100)
    print()
    print("Next: Rebuild Win/Tie/Loss tables with fixed Holm + all Phase 2 data")


if __name__ == '__main__':
    main()
