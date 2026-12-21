#!/usr/bin/env python3
"""
Create boxplots showing distribution of test Δm across 30 seeds for each method and benchmark.
This addresses the assignment requirement for boxplots showing result distributions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
DATA_FILE = Path(__file__).parent.parent / "results" / "primary" / "phase2_data_final.csv"
OUTPUT_FILE = Path(__file__).parent.parent / "paper_inputs" / "per_seed_boxplots.pdf"

# Define benchmarks and methods in display order
BENCHMARKS = ['digits6', 'synth5', 'synth10', 'synth20']
BENCHMARK_LABELS = ['Digits-6', 'Synth-5', 'Synth-10', 'Synth-20']

METHODS = ['equal', 'uncertainty', 'gradnorm', 'mgda', 'pcgrad', 'random', 'tpe', 'simplexswarm']
METHOD_LABELS = ['Equal', 'Uncert.', 'GradNorm', 'MGDA', 'PCGrad', 'Random', 'TPE', 'SimplexSwarm']

def main():
    print("Loading data from:", DATA_FILE)
    
    # Load data
    df = pd.read_csv(DATA_FILE)
    
    # Normalize benchmark and method names (handle case variations)
    df['benchmark'] = df['benchmark'].str.lower().str.replace('-', '')
    df['method'] = df['method'].str.lower()
    
    print(f"Loaded {len(df)} rows")
    print(f"Unique benchmarks: {sorted(df['benchmark'].unique())}")
    print(f"Unique methods: {sorted(df['method'].unique())}")
    print(f"Unique seeds: {sorted(df['seed'].unique())}")
    
    # Create figure with 2x2 subplots (one per benchmark)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Flatten axes for easier iteration
    axes = axes.flatten()
    
    for idx, (benchmark, label) in enumerate(zip(BENCHMARKS, BENCHMARK_LABELS)):
        ax = axes[idx]
        
        # Extract data for this benchmark
        benchmark_data = df[df['benchmark'] == benchmark]
        
        # Collect data for each method
        data_per_method = []
        labels_for_plot = []
        
        for method, method_label in zip(METHODS, METHOD_LABELS):
            method_data = benchmark_data[benchmark_data['method'] == method]['delta_m'].values
            
            if len(method_data) > 0:
                data_per_method.append(method_data)
                labels_for_plot.append(method_label)
                print(f"{benchmark}/{method}: {len(method_data)} data points, "
                      f"median={np.median(method_data):.2f}")
            else:
                print(f"WARNING: No data for {benchmark}/{method}")
        
        # Create boxplot
        bp = ax.boxplot(data_per_method, 
                        labels=labels_for_plot,
                        patch_artist=True,
                        showfliers=True,
                        widths=0.6)
        
        # Style the boxplot
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        
        for whisker in bp['whiskers']:
            whisker.set(linewidth=1.0)
        
        for cap in bp['caps']:
            cap.set(linewidth=1.0)
        
        for median in bp['medians']:
            median.set(color='red', linewidth=1.5)
        
        # Styling
        ax.set_ylabel('Δm (%)' if idx in [0, 2] else '', fontsize=11)  # Only left column
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=45, labelsize=9)
        ax.tick_params(axis='y', labelsize=9)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add horizontal line at 0
        ax.axhline(y=0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    
    plt.tight_layout()
    
    # Save figure
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_FILE, bbox_inches='tight', dpi=300)
    print(f"\n✓ Boxplot saved to: {OUTPUT_FILE}")
    print(f"  Size: {OUTPUT_FILE.stat().st_size / 1024:.1f} KB")
    
    # Also show summary statistics
    print("\n" + "="*70)
    print("SUMMARY STATISTICS BY BENCHMARK AND METHOD")
    print("="*70)
    
    for benchmark, label in zip(BENCHMARKS, BENCHMARK_LABELS):
        print(f"\n{label}:")
        print("-" * 60)
        benchmark_data = df[df['benchmark'] == benchmark]
        
        for method, method_label in zip(METHODS, METHOD_LABELS):
            method_data = benchmark_data[benchmark_data['method'] == method]['delta_m'].values
            if len(method_data) > 0:
                print(f"  {method_label:12s}: n={len(method_data):2d}, "
                      f"median={np.median(method_data):7.2f}, "
                      f"mean={np.mean(method_data):7.2f}, "
                      f"std={np.std(method_data):6.2f}")

if __name__ == '__main__':
    main()
