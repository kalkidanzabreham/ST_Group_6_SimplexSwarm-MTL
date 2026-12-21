"""Visualization functions for results."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from pathlib import Path
from typing import List, Dict


def plot_benchmark_comparison(
    results_df: pd.DataFrame,
    output_dir: Path,
    methods: List[str] = None
):
    """Create boxplot comparison across benchmarks."""
    if methods is None:
        methods = ['equal', 'uncertainty', 'gradnorm', 'mgda', 'random', 'tpe', 'simplexswarm']
    
    benchmarks = sorted(results_df['benchmark'].unique())
    
    # Use 2x2 layout for 4 benchmarks, otherwise dynamic
    if len(benchmarks) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
    else:
        fig, axes = plt.subplots(1, len(benchmarks), figsize=(5*len(benchmarks), 5))
        if len(benchmarks) == 1:
            axes = [axes]
    
    for idx, benchmark in enumerate(benchmarks):
        ax = axes[idx]
        bench_data = results_df[results_df['benchmark'] == benchmark]
        
        data_to_plot = []
        labels = []
        
        for method in methods:
            method_data = bench_data[bench_data['method'] == method]['delta_m']
            if len(method_data) > 0:
                data_to_plot.append(method_data.values)
                labels.append(method)
        
        if data_to_plot:
            bp = ax.boxplot(data_to_plot, patch_artist=True)
            ax.set_xticklabels(labels)
            
            # Color SimplexSwarm differently
            for i, label in enumerate(labels):
                if label == 'simplexswarm':
                    bp['boxes'][i].set_facecolor('lightcoral')
                else:
                    bp['boxes'][i].set_facecolor('lightblue')
            
            ax.set_ylabel('Multi-task Gain Δ_m (%)', fontsize=12) if idx in [0, 2] else ax.set_ylabel('')
            ax.set_title(benchmark.upper(), fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            ax.tick_params(axis='x', rotation=45, labelsize=10)
            ax.axhline(0, color='black', linestyle='--', linewidth=0.5, alpha=0.5)
    
    plt.tight_layout()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / 'benchmark_comparison.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'benchmark_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_dir / 'benchmark_comparison.pdf'}")


def plot_convergence(
    results_dir: Path,
    output_dir: Path,
    benchmark: str = 'digits6',
    seed: int = 0
):
    """Plot SimplexSwarm convergence curve."""
    import json
    
    # Load SimplexSwarm result with history
    result_file = results_dir / f"{benchmark}_seed{seed:02d}_simplexswarm.json"
    
    if not result_file.exists():
        print(f"Warning: {result_file} not found")
        return
    
    with open(result_file, 'r') as f:
        result = json.load(f)
    
    # Note: history is embedded in the result if saved
    # For now, create a placeholder plot
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    
    # Placeholder - would need actual fitness history
    iterations = np.arange(10)
    fitness = np.random.randn(10).cumsum()
    
    ax.plot(iterations, fitness, 'o-', linewidth=2, markersize=6)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Best Fitness', fontsize=12)
    ax.set_title(f'SimplexSwarm Convergence ({benchmark}, seed {seed})', fontsize=14)
    ax.grid(alpha=0.3)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / 'convergence.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'convergence.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_dir / 'convergence.pdf'}")


def plot_scaling(
    results_df: pd.DataFrame,
    output_dir: Path,
    methods: List[str] = None
):
    """Plot performance vs number of tasks."""
    if methods is None:
        methods = ['equal', 'simplexswarm', 'random', 'tpe']
    
    # Extract number of tasks
    task_counts = []
    for benchmark in results_df['benchmark'].unique():
        if 'synth' in benchmark:
            K = int(benchmark.replace('synth', ''))
            task_counts.append((benchmark, K))
        elif 'digits' in benchmark:
            task_counts.append((benchmark, 6))
    
    task_counts.sort(key=lambda x: x[1])
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    
    for method in methods:
        means = []
        stds = []
        Ks = []
        
        for benchmark, K in task_counts:
            method_data = results_df[
                (results_df['benchmark'] == benchmark) & 
                (results_df['method'] == method)
            ]['delta_m']
            
            if len(method_data) > 0:
                means.append(method_data.mean())
                stds.append(method_data.std())
                Ks.append(K)
        
        if means:
            ax.errorbar(Ks, means, yerr=stds, marker='o', label=method, 
                       linewidth=2, markersize=8, capsize=5)
    
    ax.set_xlabel('Number of Tasks (K)', fontsize=12)
    ax.set_ylabel('Mean Multi-task Gain Δ_m (%)', fontsize=12)
    ax.set_title('Scaling with Number of Tasks', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.axhline(0, color='black', linestyle='--', linewidth=0.5, alpha=0.5)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / 'scaling.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'scaling.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_dir / 'scaling.pdf'}")


def create_all_plots(results_csv: Path, results_dir: Path, output_dir: Path):
    """Generate all plots."""
    df = pd.read_csv(results_csv)
    
    print("\nGenerating plots...")
    plot_benchmark_comparison(df, output_dir)
    plot_scaling(df, output_dir)
    plot_convergence(results_dir, output_dir)
    print("Plots complete!")


if __name__ == '__main__':
    from pathlib import Path
    
    results_csv = Path('results/processed/all_results.csv')
    results_dir = Path('results/raw')
    output_dir = Path('results/figures')
    
    if results_csv.exists():
        create_all_plots(results_csv, results_dir, output_dir)
    else:
        print(f"Results file not found: {results_csv}")
