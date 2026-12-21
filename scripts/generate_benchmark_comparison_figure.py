#!/usr/bin/env python3
"""
ITEM 4: BENCHMARK FIGURE FROM PHASE 2

Regenerate from results/phase2_data_final.csv (1920 rows):
- Four primary benchmarks
- 8 methods including PCGrad (shuffled)
- Labels: GradNorm / MGDA-UB / PCGrad / TPE / SimplexSwarm
- Vector PDF+SVG

Print raw output only.
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 80)
print("ITEM 4: BENCHMARK FIGURE FROM PHASE 2")
print("=" * 80)
print()

# Load phase2 data
df = pd.read_csv('results/phase2_data_final.csv')

print(f"Loaded {len(df)} rows from phase2_data_final.csv")
print()

# Configuration
benchmarks = ['digits6', 'synth5', 'synth10', 'synth20']
benchmark_labels = {
    'digits6': 'Digits-6',
    'synth5': 'Synth-5',
    'synth10': 'Synth-10',
    'synth20': 'Synth-20'
}

methods = ['equal', 'uncertainty', 'gradnorm', 'mgda', 'pcgrad', 'random', 'tpe', 'simplexswarm']
method_labels = {
    'equal': 'Equal',
    'uncertainty': 'Uncertainty',
    'gradnorm': 'GradNorm',
    'mgda': 'MGDA-UB',
    'pcgrad': 'PCGrad',
    'random': 'Random',
    'tpe': 'TPE',
    'simplexswarm': 'SimplexSwarm'
}

method_colors = {
    'equal': '#1f77b4',
    'uncertainty': '#ff7f0e',
    'gradnorm': '#2ca02c',
    'mgda': '#d62728',
    'pcgrad': '#9467bd',
    'random': '#8c564b',
    'tpe': '#e377c2',
    'simplexswarm': '#7f7f7f'
}

print("Computing statistics...")
print()

# Compute mean and std for each method on each benchmark
results_summary = []

for benchmark in benchmarks:
    print(f"{benchmark_labels[benchmark]}:")
    
    for method in methods:
        method_data = df[
            (df['benchmark'] == benchmark) &
            (df['method'] == method)
        ]
        
        if len(method_data) == 0:
            print(f"  {method_labels[method]:>15}: NO DATA")
            continue
        
        delta_m_values = method_data['delta_m'].values
        mean_val = np.mean(delta_m_values)
        std_val = np.std(delta_m_values, ddof=1)
        n = len(delta_m_values)
        
        results_summary.append({
            'benchmark': benchmark,
            'method': method,
            'mean': mean_val,
            'std': std_val,
            'n': n
        })
        
        print(f"  {method_labels[method]:>15}: mean={mean_val:>7.2f}, std={std_val:>6.2f}, n={n}")
    
    print()

df_summary = pd.DataFrame(results_summary)

# Assert n > 0 for all entries
for _, row in df_summary.iterrows():
    assert row['n'] > 0, f"n=0 for {row['benchmark']} {row['method']}"

print("✓ All entries have n > 0")
print()

# Create figure with 2x2 layout
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

for idx, benchmark in enumerate(benchmarks):
    ax = axes[idx]
    
    bench_data = df_summary[df_summary['benchmark'] == benchmark]
    
    # Sort by mean value
    bench_data = bench_data.sort_values('mean', ascending=False)
    
    x_pos = np.arange(len(bench_data))
    
    colors = [method_colors[m] for m in bench_data['method']]
    
    bars = ax.bar(x_pos, bench_data['mean'], yerr=bench_data['std'],
                  capsize=5, color=colors, alpha=0.7, edgecolor='black', linewidth=1.2)
    
    ax.set_xlabel('Method', fontsize=11)
    # Only show y-label on left column (indices 0, 2)
    if idx in [0, 2]:
        ax.set_ylabel('Test Δm (%)', fontsize=12)
    ax.set_title(benchmark_labels[benchmark], fontsize=13, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([method_labels[m] for m in bench_data['method']],
                       rotation=45, ha='right', fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

plt.tight_layout()

# Save
output_dir = Path('paper_inputs/figs')
output_dir.mkdir(parents=True, exist_ok=True)

for fmt in ['pdf', 'svg']:
    outfile = output_dir / f'benchmark_comparison_phase2.{fmt}'
    plt.savefig(outfile, format=fmt, bbox_inches='tight', dpi=300)
    print(f"Saved: {outfile}")

plt.close()
print()

# Print summary table
print("=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print()

for benchmark in benchmarks:
    print(f"{benchmark_labels[benchmark]}:")
    bench_data = df_summary[df_summary['benchmark'] == benchmark].sort_values('mean', ascending=False)
    
    print(f"  {'Method':<15} {'Mean':>8} {'Std':>8} {'n':>4}")
    print("  " + "-" * 40)
    
    for _, row in bench_data.iterrows():
        print(f"  {method_labels[row['method']]:<15} {row['mean']:>8.2f} {row['std']:>8.2f} {int(row['n']):>4}")
    
    print()

print("=" * 80)
print("END OF ITEM 4")
print("=" * 80)
