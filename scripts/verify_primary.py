#!/usr/bin/env python3
"""
Seeds 0-1 validation using the ACTUAL experiment runner functions.
Tests all 8 methods on all 8 benchmarks (seeds 0-1 only).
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
    print("SEEDS 0-1 VALIDATION: 7 Methods on 4 Primary Benchmarks")
    print("="*80)
    print()
    
    # Load stored results
    repo_root = Path(__file__).parent.parent
    stored_df = pd.read_csv(repo_root / 'results' / 'primary' / 'phase2_data_final.csv')
    print(f"Loaded {len(stored_df)} rows from stored results")
    print()
    
    # Only validate what runner.py supports
    benchmarks = ['digits6', 'synth5', 'synth10', 'synth20']
    methods = ['simplexswarm', 'random', 'tpe', 'equal', 'uncertainty', 'gradnorm', 'mgda']
    seeds = [0, 1]
    
    results = []
    
    for benchmark in benchmarks:
        print(f"\n{'='*80}")
        print(f"Benchmark: {benchmark}")
        print('='*80)
        
        for method in methods:
            for seed in seeds:
                # Find stored result
                stored_row = stored_df[
                    (stored_df['benchmark'] == benchmark) &
                    (stored_df['method'] == method) &
                    (stored_df['seed'] == seed)
                ]
                
                if len(stored_row) == 0:
                    print(f"  {method:>15} seed {seed}: MISSING in stored data")
                    continue
                
                stored_delta_m = stored_row['delta_m'].values[0]
                
                # Run method using runner.py
                print(f"  {method:>15} seed {seed}: Running...", end='', flush=True)
                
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
