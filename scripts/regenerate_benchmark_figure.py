#!/usr/bin/env python3
"""Regenerate benchmark comparison figure with 2x2 layout."""

import pandas as pd
from pathlib import Path
from src.visualization.plots import plot_benchmark_comparison

# Load results
results_csv = Path('results/primary/phase2_data_final.csv')
df = pd.read_csv(results_csv)

# Filter to primary benchmarks only
primary_benchmarks = ['digits6', 'synth5', 'synth10', 'synth20']
df_primary = df[df['benchmark'].isin(primary_benchmarks)]

print(f"Loaded {len(df_primary)} rows from {len(primary_benchmarks)} primary benchmarks")
print(f"Benchmarks: {sorted(df_primary['benchmark'].unique())}")
print(f"Methods: {sorted(df_primary['method'].unique())}")

# Generate figure
output_dir = Path('paper_inputs/figs')
plot_benchmark_comparison(df_primary, output_dir)

print("\n✓ Benchmark comparison figure regenerated with 2x2 layout")
print(f"  Saved to: {output_dir / 'benchmark_comparison.pdf'}")
