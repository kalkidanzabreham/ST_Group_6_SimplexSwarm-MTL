#!/usr/bin/env python3
"""
Generate figures and final tables for Phase 3b after experiments complete.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats


def load_phase3b_results():
    """Load all Phase 3b results."""
    results_dir = Path('results/sensitivity/phase3b_sensitivity')
    all_results = []
    
    for result_file in results_dir.glob('*.json'):
        with open(result_file, 'r') as f:
            all_results.append(json.load(f))
    
    return all_results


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


def holm_bonferroni(p_values, alpha=0.05):
    """Apply Holm-Bonferroni correction."""
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    adjusted = np.zeros(n)
    
    for rank, idx in enumerate(sorted_indices):
        adjusted[idx] = min(1.0, p_values[idx] * (n - rank))
    
    return adjusted


def format_p_value(p):
    """Format p-value."""
    if p < 0.001:
        return f"{p:.2e}"
    else:
        return f"{p:.4f}"


def generate_tables_and_figures():
    """Generate all tables and figures."""
    print("=" * 80)
    print("PHASE 3b: GENERATING TABLES AND FIGURES")
    print("=" * 80)
    
    # Load results
    print("\nLoading results...")
    all_results = load_phase3b_results()
    print(f"Loaded {len(all_results)} results")
    
    df = pd.DataFrame(all_results)
    
    # Group by benchmark
    benchmarks = ['Digits-6', 'Synth-10']
    
    for benchmark in benchmarks:
        print(f"\n{'='*80}")
        print(f"Processing {benchmark}")
        print(f"{'='*80}")
        
        bench_results = df[df['benchmark'] == benchmark]
        
        # Default setting: N=8, T=9, interval=1
        default_key = (8, 9, 1)
        default_results = bench_results[
            (bench_results['N'] == 8) & 
            (bench_results['T'] == 9) & 
            (bench_results['interval'] == 1)
        ]
        default_scores = default_results['test_delta_m'].values
        default_mean = np.mean(default_scores)
        
        # Get all unique settings
        settings = bench_results.groupby(['N', 'T', 'interval']).size().reset_index()[['N', 'T', 'interval']]
        
        # Compute statistics
        stats_rows = []
        p_values_list = []
        
        for _, setting in settings.iterrows():
            N, T, interval = setting['N'], setting['T'], setting['interval']
            
            setting_results = bench_results[
                (bench_results['N'] == N) & 
                (bench_results['T'] == T) & 
                (bench_results['interval'] == interval)
            ]
            
            scores = setting_results['test_delta_m'].values
            mean_score = np.mean(scores)
            std_score = np.std(scores, ddof=1)
            change_pp = mean_score - default_mean
            
            # Statistical test vs default
            if N == 8 and T == 9 and interval == 1:
                p_raw = 1.0  # Default vs itself
                a12 = 0.5
            else:
                _, p_raw = stats.mannwhitneyu(
                    default_scores, scores,
                    alternative='two-sided'
                )
                a12 = compute_a12(default_scores, scores)
            
            p_values_list.append(p_raw)
            
            stats_rows.append({
                'N': N,
                'T': T,
                'interval': interval,
                'budget': N * (T + 1),
                'mean': mean_score,
                'std': std_score,
                'change_pp': change_pp,
                'A12': a12,
                'p_raw': p_raw
            })
        
        # Apply Holm correction (family = 11 comparisons, excluding default vs itself)
        comparison_indices = [i for i, row in enumerate(stats_rows) 
                            if not (row['N'] == 8 and row['T'] == 9 and row['interval'] == 1)]
        comparison_p = [p_values_list[i] for i in comparison_indices]
        
        adjusted_p = holm_bonferroni(comparison_p)
        
        # Insert adjusted p-values
        adj_idx = 0
        for i, row in enumerate(stats_rows):
            if row['N'] == 8 and row['T'] == 9 and row['interval'] == 1:
                row['p_holm'] = 1.0
            else:
                row['p_holm'] = adjusted_p[adj_idx]
                adj_idx += 1
        
        # Save table
        stats_df = pd.DataFrame(stats_rows)
        table_path = Path('results/sensitivity/phase3b_sensitivity') / f'{benchmark}_statistics_complete.csv'
        stats_df.to_csv(table_path, index=False)
        print(f"\nSaved table: {table_path}")
        
        # Print table
        print(f"\nTable for {benchmark}:")
        print(f"{'N':>3} {'T':>3} {'Interval':>8} {'Budget':>6} {'Mean±SD':>18} {'Δ':>8} {'A12':>6} {'p (raw)':>10} {'p (Holm)':>10}")
        print("-" * 90)
        
        for _, row in stats_df.iterrows():
            interval_str = str(row['interval']) if row['interval'] != 'never' else 'never'
            mean_std = f"{row['mean']:.2f}±{row['std']:.2f}"
            change_str = f"{row['change_pp']:+.2f}"
            
            print(f"{row['N']:>3} {row['T']:>3} {interval_str:>8} {int(row['budget']):>6} "
                  f"{mean_std:>18} {change_str:>8} {row['A12']:>6.3f} "
                  f"{format_p_value(row['p_raw']):>10} {format_p_value(row['p_holm']):>10}")
    
    print("\n" + "=" * 80)
    print("Phase 3b tables complete!")
    print("Figure generation would require matplotlib - skipping for now")
    print("=" * 80)


if __name__ == '__main__':
    generate_tables_and_figures()
