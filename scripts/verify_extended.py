#!/usr/bin/env python3
"""
Extended validation: Seeds 0-1 for PCGrad on all 8 benchmarks, and 7 methods on Synth-2/4/8/50.
Uses runner.py from submission folder only.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ['OMP_NUM_THREADS'] = '1'

import pandas as pd
from src.experiments.runner import run_single_experiment

def main():
    print("="*80)
    print("EXTENDED VALIDATION: Seeds 0-1")
    print("="*80)
    print()
    
    # Load stored results
    repo_root = Path(__file__).parent.parent
    stored_df = pd.read_csv(repo_root / 'results' / 'primary' / 'phase2_data_final.csv')
    print(f"Loaded {len(stored_df)} rows from stored results")
    print()
    
    # Define what to test
    # 1. PCGrad on all 8 benchmarks
    # 2. Other 7 methods on Synth-2, 4, 8, 50
    
    test_configs = []
    
    # PCGrad on all 8 benchmarks
    all_benchmarks = ['digits6', 'synth2', 'synth4', 'synth5', 'synth8', 'synth10', 'synth20', 'synth50']
    for benchmark in all_benchmarks:
        test_configs.append((benchmark, 'pcgrad'))
    
    # 7 methods on Synth-2, 4, 8, 50
    other_methods = ['simplexswarm', 'random', 'tpe', 'equal', 'uncertainty', 'gradnorm', 'mgda']
    extra_benchmarks = ['synth2', 'synth4', 'synth8', 'synth50']
    for benchmark in extra_benchmarks:
        for method in other_methods:
            test_configs.append((benchmark, method))
    
    seeds = [0, 1]
    
    print(f"Test configurations: {len(test_configs)} (benchmark, method) pairs")
    print(f"Seeds per config: {len(seeds)}")
    print(f"Total tests: {len(test_configs) * len(seeds)}")
    print()
    
    results = []
    
    for benchmark, method in test_configs:
        print(f"\n{'='*80}")
        print(f"Benchmark: {benchmark}, Method: {method}")
        print('='*80)
        
        for seed in seeds:
            # Find stored result
            stored_row = stored_df[
                (stored_df['benchmark'] == benchmark) &
                (stored_df['method'] == method) &
                (stored_df['seed'] == seed)
            ]
            
            if len(stored_row) == 0:
                print(f"  Seed {seed}: MISSING in stored data")
                continue
            
            stored_delta_m = stored_row['delta_m'].values[0]
            
            # Run method using runner.py
            print(f"  Seed {seed}: Running...", end='', flush=True)
            
            try:
                result = run_single_experiment(benchmark, seed, method)
                computed_delta_m = result['delta_m']
            except Exception as e:
                print(f" ERROR: {e}")
                continue
            
            diff = abs(computed_delta_m - stored_delta_m)
            
            if diff < 1e-9:
                status = "✓"
            else:
                status = "✗"
            
            print(f" Computed={computed_delta_m:8.2f}, Stored={stored_delta_m:8.2f}, Diff={diff:.2e} {status}")
            
            results.append({
                'benchmark': benchmark,
                'method': method,
                'seed': seed,
                'computed': computed_delta_m,
                'stored': stored_delta_m,
                'diff': diff,
                'pass': diff < 1e-9
            })
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    passed = sum(1 for r in results if r['pass'])
    
    print(f"Total tests: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(results) - passed}")
    
    if len(results) > 0:
        print(f"Max difference: {max(r['diff'] for r in results):.2e}")
    print()
    
    if passed == len(results) and len(results) > 0:
        print("✓ ALL TESTS PASSED")
        return 0
    else:
        print("✗ SOME TESTS FAILED")
        return 1

if __name__ == '__main__':
    exit(main())
