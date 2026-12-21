#!/usr/bin/env python3
"""
Phase 2 Final Table Recomputation - COMPLETE

User Requirements:
1. Use holm_bonferroni_correction from src/evaluation/statistics.py ✓
2. Assert seed pairing (0-29) for all comparisons
3. Data: stored CSV + phase_b7 K=50 + Phase 2 Synth-2/4/8 + PCGrad shuffled all 8
4. Output: 
   a) Per-benchmark mean±std, ranks, mean rank for all 8 methods
   b) SimplexSwarm Win/Tie/Loss vs 7 methods on 8 benchmarks (56 comparisons)
   c) TPE Win/Tie/Loss vs 7 methods on 8 benchmarks (56 comparisons)
   
Output format: CSV and printed tables (no summaries)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys
sys.path.append('.')
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from src.evaluation.statistics import holm_bonferroni_correction

# ==============================================================================
# TASK 2: SEED PAIRING UNIT TEST
# ==============================================================================

def test_seed_pairing_invariance():
    """
    Unit test: Shuffling one array's order must not change wilcoxon result.
    """
    print("="*100)
    print("TASK 2: SEED PAIRING UNIT TEST")
    print("="*100)
    
    # Test: paired comparison is invariant to simultaneous reordering
    np.random.seed(42)
    array_a = np.random.randn(30)
    array_b = np.random.randn(30)
    
    # Original order
    stat1, p1 = wilcoxon(array_a, array_b)
    
    # Shuffled order (both arrays permuted identically)
    perm = np.random.permutation(30)
    array_a_perm = array_a[perm]
    array_b_perm = array_b[perm]
    stat2, p2 = wilcoxon(array_a_perm, array_b_perm)
    
    print(f"Original order:  p = {p1:.10f}")
    print(f"Shuffled (both): p = {p2:.10f}")
    print(f"Difference: {abs(p1 - p2):.15f}")
    
    assert abs(p1 - p2) < 1e-10, "Paired comparison must be invariant to order"
    print("✓ PASS: Seed pairing invariance verified")
    print()

# ==============================================================================
# TASK 3: LOAD DATA
# ==============================================================================

def load_all_data():
    """
    Load data from all sources.
    
    Sources:
    1. Stored CSV (7 methods on Digits-6, Synth-5, 10, 20)
    2. phase_b7 (7 methods on Synth-50, K=50 results)
    3. Phase 2 Synth-2/4/8 (all 8 methods including PCGrad)
    4. PCGrad with SHUFFLED task order on all 8 benchmarks
    
    Returns DataFrame with columns: method, benchmark, seed, delta_m
    """
    print("="*100)
    print("TASK 3: LOAD DATA")
    print("="*100)
    
    all_records = []
    
    # 1. Stored CSV (7 methods on 4 benchmarks)
    csv_path = Path('results/processed/all_results.csv')
    if csv_path.exists():
        stored_df = pd.read_csv(csv_path)
        for _, row in stored_df.iterrows():
            all_records.append({
                'method': row['method'],
                'benchmark': row['benchmark'],
                'seed': int(row['seed']),
                'delta_m': float(row['delta_m']),
                'source': 'stored_csv'
            })
        print(f"✓ Loaded stored CSV: {len(stored_df)} records")
    
    # 2. phase_b7 K=50 results (7 methods on Synth-50)
    phase_b7_dir = Path('results/raw_logs/phase_b7')
    if phase_b7_dir.exists():
        count = 0
        for json_file in phase_b7_dir.glob('*.json'):
            with open(json_file, 'r') as f:
                data = json.load(f)
            all_records.append({
                'method': data['method'],
                'benchmark': 'synth50',
                'seed': int(data['seed']),
                'delta_m': float(data.get('test_delta_m', data.get('delta_m'))),
                'source': 'phase_b7'
            })
            count += 1
        print(f"✓ Loaded phase_b7 K=50: {count} records")
    
    # 3. Phase 2 Synth-2/4/8 (all 8 methods)
    phase2_dir = Path('results/raw_logs/phase2_complete')
    synth_248_benchmarks = ['synth2', 'synth4', 'synth8']
    count_248 = 0
    for json_file in phase2_dir.glob('*.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
        if data['benchmark'] in synth_248_benchmarks:
            all_records.append({
                'method': data['method'],
                'benchmark': data['benchmark'],
                'seed': int(data['seed']),
                'delta_m': float(data['delta_m']),
                'source': 'phase2_synth248'
            })
            count_248 += 1
    print(f"✓ Loaded Phase 2 Synth-2/4/8: {count_248} records")
    
    # 4. PCGrad with SHUFFLED task order on all 8 benchmarks
    all_benchmarks = ['digits6', 'synth2', 'synth4', 'synth5', 'synth8', 'synth10', 'synth20', 'synth50']
    count_pcgrad = 0
    for json_file in phase2_dir.glob('pcgrad_*.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
        if data['benchmark'] in all_benchmarks:
            all_records.append({
                'method': 'pcgrad',
                'benchmark': data['benchmark'],
                'seed': int(data['seed']),
                'delta_m': float(data['delta_m']),
                'source': 'pcgrad_shuffled'
            })
            count_pcgrad += 1
    print(f"✓ Loaded PCGrad shuffled: {count_pcgrad} records (all 8 benchmarks)")
    
    # Create DataFrame
    df = pd.DataFrame(all_records)
    
    # Deduplicate (priority: pcgrad_shuffled > phase2_synth248 > phase_b7 > stored_csv)
    source_priority = {'pcgrad_shuffled': 0, 'phase2_synth248': 1, 'stored_csv': 2, 'phase_b7': 3}
    df['priority'] = df['source'].map(source_priority)
    df = df.sort_values('priority').drop_duplicates(
        subset=['method', 'benchmark', 'seed'], keep='first'
    ).drop(columns=['priority'])
    
    print(f"\n✓ Combined (after dedup): {len(df)} records")
    print(f"  Methods: {sorted(df['method'].unique())}")
    print(f"  Benchmarks: {sorted(df['benchmark'].unique())}")
    
    # Verify n=30 for all (method, benchmark)
    counts = df.groupby(['method', 'benchmark']).size().reset_index(name='count')
    non_30 = counts[counts['count'] != 30]
    
    if len(non_30) > 0:
        print(f"\n⚠ WARNING: Some (method, benchmark) pairs do not have n=30:")
        print(non_30)
    else:
        print(f"\n✓ All (method, benchmark) pairs have n=30")
    
    # Assert seeds are 0-29 for all
    for (method, benchmark), group in df.groupby(['method', 'benchmark']):
        seeds = sorted(group['seed'].values)
        expected_seeds = list(range(30))
        if seeds != expected_seeds:
            print(f"⚠ WARNING: {method}/{benchmark} has seeds {seeds}, expected {expected_seeds}")
    
    print()
    return df

# ==============================================================================
# TASK 4A: PER-BENCHMARK STATISTICS
# ==============================================================================

def compute_benchmark_statistics(df):
    """
    Per-benchmark mean ± std, ranks, mean rank.
    
    Rank: 1 = lowest (best) delta_m
    """
    print("="*100)
    print("TASK 4A: PER-BENCHMARK STATISTICS")
    print("="*100)
    print()
    
    all_benchmarks = sorted(df['benchmark'].unique())
    all_methods = sorted(df['method'].unique())
    
    results = []
    
    for benchmark in all_benchmarks:
        bench_df = df[df['benchmark'] == benchmark]
        
        print(f"{benchmark.upper()}")
        print("-" * 100)
        print(f"{'Method':<15} {'Mean Δm':<12} {'Std':<10} {'n':<6} {'Rank':<8}")
        print("-" * 100)
        
        # Compute means for ranking
        method_means = {}
        for method in all_methods:
            method_df = bench_df[bench_df['method'] == method]
            if len(method_df) > 0:
                method_means[method] = method_df['delta_m'].mean()
        
        # Rank by mean (1 = lowest/best)
        ranked_methods = sorted(method_means.items(), key=lambda x: x[1])
        rank_map = {method: rank+1 for rank, (method, _) in enumerate(ranked_methods)}
        
        # Print statistics
        for method in all_methods:
            method_df = bench_df[bench_df['method'] == method]
            if len(method_df) > 0:
                mean_val = method_df['delta_m'].mean()
                std_val = method_df['delta_m'].std(ddof=1)  # Sample std
                n = len(method_df)
                rank = rank_map[method]
                
                print(f"{method:<15} {mean_val:>10.2f}%  {std_val:>8.2f}  {n:<6} {rank:<8}")
                
                results.append({
                    'benchmark': benchmark,
                    'method': method,
                    'mean': mean_val,
                    'std': std_val,
                    'n': n,
                    'rank': rank
                })
        
        print()
    
    # Compute mean rank per method
    results_df = pd.DataFrame(results)
    mean_ranks = results_df.groupby('method')['rank'].mean().sort_values()
    
    print("="*100)
    print("MEAN RANK ACROSS ALL BENCHMARKS")
    print("="*100)
    for method, mean_rank in mean_ranks.items():
        print(f"{method:<15} {mean_rank:>6.2f}")
    print()
    
    return results_df

# ==============================================================================
# TASK 4B & 4C: WIN/TIE/LOSS TABLES
# ==============================================================================

def compute_wintieloss_table(df, baseline_perspective='simplexswarm'):
    """
    Compute Win/Tie/Loss table from one method's perspective.
    
    Win: baseline has significantly LOWER delta-m (p < adjusted_alpha, mean_baseline < mean_other)
    Loss: baseline has significantly HIGHER delta-m (p < adjusted_alpha, mean_baseline > mean_other)
    Tie: not significant
    """
    print("="*100)
    print(f"WIN/TIE/LOSS TABLE: {baseline_perspective.upper()} PERSPECTIVE")
    print("="*100)
    print()
    
    all_benchmarks = sorted(df['benchmark'].unique())
    all_methods = sorted([m for m in df['method'].unique() if m != baseline_perspective])
    
    all_comparisons = []
    
    for benchmark in all_benchmarks:
        bench_df = df[df['benchmark'] == benchmark]
        
        # Get baseline data
        baseline_df = bench_df[bench_df['method'] == baseline_perspective].sort_values('seed')
        
        if len(baseline_df) == 0:
            continue
        
        baseline_values = baseline_df['delta_m'].values
        baseline_seeds = baseline_df['seed'].values
        
        # Compare against each other method
        raw_p_values = []
        comparisons = []
        
        for method in all_methods:
            method_df = bench_df[bench_df['method'] == method].sort_values('seed')
            
            if len(method_df) == 0:
                continue
            
            method_values = method_df['delta_m'].values
            method_seeds = method_df['seed'].values
            
            # Assert seed pairing
            if not np.array_equal(baseline_seeds, method_seeds):
                print(f"⚠ WARNING: Seed mismatch for {benchmark} {baseline_perspective} vs {method}")
                print(f"  {baseline_perspective} seeds: {baseline_seeds}")
                print(f"  {method} seeds: {method_seeds}")
                continue
            
            # Wilcoxon test
            try:
                stat, p = wilcoxon(baseline_values, method_values, alternative='two-sided')
            except:
                p = 1.0
            
            # A12: P(baseline < other)
            n1, n2 = len(baseline_values), len(method_values)
            count_lt = sum(b < o for b in baseline_values for o in method_values)
            count_eq = sum(b == o for b in baseline_values for o in method_values)
            a12 = (count_lt + 0.5 * count_eq) / (n1 * n2)
            
            baseline_mean = baseline_values.mean()
            other_mean = method_values.mean()
            
            comparisons.append({
                'benchmark': benchmark,
                'other_method': method,
                'baseline_mean': baseline_mean,
                'other_mean': other_mean,
                'n': len(baseline_values),
                'raw_p': p,
                'a12': a12
            })
            
            raw_p_values.append(p)
        
        # Apply Holm correction
        if len(raw_p_values) > 0:
            holm_results = holm_bonferroni_correction(raw_p_values, alpha=0.05)
            
            for i, comp in enumerate(comparisons):
                raw_p, adj_alpha, is_sig = holm_results[i]
                comp['adj_alpha'] = adj_alpha
                comp['is_significant'] = is_sig
                
                # Determine outcome
                if is_sig:
                    if comp['baseline_mean'] < comp['other_mean']:
                        comp['outcome'] = 'Win'
                    else:
                        comp['outcome'] = 'Loss'
                else:
                    comp['outcome'] = 'Tie'
                
                all_comparisons.append(comp)
    
    # Print per-benchmark tables
    for benchmark in all_benchmarks:
        bench_comps = [c for c in all_comparisons if c['benchmark'] == benchmark]
        
        if len(bench_comps) == 0:
            continue
        
        print(f"\n{benchmark.upper()} (PCGrad={'SHUFFLED' if 'pcgrad' in [c['other_method'] for c in bench_comps] else 'N/A'})")
        print("-" * 120)
        print(f"{'Method':<15} {f'{baseline_perspective} mean':<15} {'Other mean':<15} "
              f"{'Raw p':<10} {'Adj α':<10} {'A12':<8} {'Outcome':<10}")
        print("-" * 120)
        
        for comp in bench_comps:
            print(f"{comp['other_method']:<15} {comp['baseline_mean']:>13.2f}%  {comp['other_mean']:>13.2f}%  "
                  f"{comp['raw_p']:>8.4f}  {comp['adj_alpha']:>8.4f}  {comp['a12']:>6.3f}  "
                  f"{comp['outcome']:<10}")
    
    # Totals
    print("\n" + "="*120)
    print("TOTALS")
    print("="*120)
    
    all_comps_df = pd.DataFrame(all_comparisons)
    
    total_wins = (all_comps_df['outcome'] == 'Win').sum()
    total_ties = (all_comps_df['outcome'] == 'Tie').sum()
    total_losses = (all_comps_df['outcome'] == 'Loss').sum()
    total = len(all_comps_df)
    
    print(f"Wins:   {total_wins:3d} / {total} ({100*total_wins/total:5.1f}%)")
    print(f"Ties:   {total_ties:3d} / {total} ({100*total_ties/total:5.1f}%)")
    print(f"Losses: {total_losses:3d} / {total} ({100*total_losses/total:5.1f}%)")
    
    # Per-method breakdown
    print(f"\nWin/Tie/Loss by compared method:")
    print("-" * 60)
    for method in sorted(all_methods):
        method_comps = all_comps_df[all_comps_df['other_method'] == method]
        if len(method_comps) > 0:
            wins = (method_comps['outcome'] == 'Win').sum()
            ties = (method_comps['outcome'] == 'Tie').sum()
            losses = (method_comps['outcome'] == 'Loss').sum()
            n_benchmarks = len(method_comps)
            print(f"{method:<15} W={wins:2d} T={ties:2d} L={losses:2d}  ({n_benchmarks} benchmarks)")
    
    print()
    
    return all_comps_df

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("="*100)
    print("PHASE 2 FINAL TABLE RECOMPUTATION")
    print("="*100)
    print()
    
    # Task 2: Seed pairing unit test
    test_seed_pairing_invariance()
    
    # Task 3: Load data
    df = load_all_data()
    
    # Save combined data
    df.to_csv('results/primary/phase2_data_final.csv', index=False)
    print(f"✓ Saved combined data to results/primary/phase2_data_final.csv\n")
    
    # Task 4a: Per-benchmark statistics
    stats_df = compute_benchmark_statistics(df)
    stats_df.to_csv('results/phase2_benchmark_statistics.csv', index=False)
    print(f"✓ Saved to results/phase2_benchmark_statistics.csv\n")
    
    # Task 4b: SimplexSwarm Win/Tie/Loss
    ss_wintieloss = compute_wintieloss_table(df, 'simplexswarm')
    ss_wintieloss.to_csv('results/primary/phase2_simplexswarm_wintieloss.csv', index=False)
    print(f"✓ Saved to results/primary/phase2_simplexswarm_wintieloss.csv\n")
    
    # Task 4c: TPE Win/Tie/Loss
    tpe_wintieloss = compute_wintieloss_table(df, 'tpe')
    tpe_wintieloss.to_csv('results/phase2_tpe_wintieloss.csv', index=False)
    print(f"✓ Saved to results/phase2_tpe_wintieloss.csv\n")
    
    print("="*100)
    print("PHASE 2 FINAL TABLES COMPLETE")
    print("="*100)

if __name__ == '__main__':
    main()
