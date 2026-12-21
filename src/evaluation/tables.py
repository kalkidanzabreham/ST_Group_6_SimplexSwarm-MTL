"""Generate LaTeX and CSV tables."""
import pandas as pd
import numpy as np
from pathlib import Path


def create_main_results_table(summary_df: pd.DataFrame, output_dir: Path):
    """Create main results table with mean ± std."""
    
    # Pivot to get methods as rows, benchmarks as columns
    pivot = summary_df.pivot(index='method', columns='benchmark', values=['mean', 'std'])
    
    # Format as mean ± std
    table_data = []
    methods = pivot.index
    benchmarks = summary_df['benchmark'].unique()
    
    for method in methods:
        row = {'Method': method}
        for benchmark in benchmarks:
            if (benchmark in pivot['mean'].columns):
                mean = pivot['mean'][benchmark][method]
                std = pivot['std'][benchmark][method]
                if pd.notna(mean):
                    row[benchmark] = f"{mean:.1f} ± {std:.1f}"
                else:
                    row[benchmark] = "—"
        table_data.append(row)
    
    df = pd.DataFrame(table_data)
    
    # Save CSV
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'main_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    
    # Save LaTeX
    latex = df.to_latex(index=False, escape=False)
    latex_path = output_dir / 'main_results.tex'
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"Saved: {latex_path}")
    
    return df


def create_statistical_tests_table(stat_df: pd.DataFrame, output_dir: Path):
    """Create statistical tests summary table."""
    
    # Format for display
    display_df = stat_df[['benchmark', 'method', 'win_rate', 'raw_p_value', 
                           'adjusted_alpha', 'is_significant']].copy()
    
    display_df['win_rate'] = display_df['win_rate'].apply(lambda x: f"{x:.1f}%")
    display_df['raw_p_value'] = display_df['raw_p_value'].apply(lambda x: f"{x:.4f}")
    display_df['adjusted_alpha'] = display_df['adjusted_alpha'].apply(lambda x: f"{x:.4f}")
    display_df['is_significant'] = display_df['is_significant'].apply(lambda x: "✓" if x else "")
    
    display_df.columns = ['Benchmark', 'Baseline', 'Win Rate', 'p-value', 'α (Holm)', 'Significant']
    
    # Save CSV
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'statistical_tests.csv'
    display_df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    
    # Save LaTeX
    latex = display_df.to_latex(index=False, escape=False)
    latex_path = output_dir / 'statistical_tests.tex'
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"Saved: {latex_path}")
    
    return display_df


def create_runtime_table(results_df: pd.DataFrame, output_dir: Path):
    """Create runtime comparison table."""
    
    if 'runtime' not in results_df.columns:
        return None
    
    runtime_summary = results_df.groupby(['benchmark', 'method'])['runtime'].agg([
        'mean', 'std', 'min', 'max'
    ]).reset_index()
    
    # Format
    runtime_summary['mean'] = runtime_summary['mean'].apply(lambda x: f"{x:.1f}s")
    runtime_summary['std'] = runtime_summary['std'].apply(lambda x: f"{x:.1f}s")
    
    # Save CSV
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'runtime.csv'
    runtime_summary.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    
    return runtime_summary


def generate_all_tables(
    results_csv: Path,
    summary_csv: Path,
    stat_csv: Path,
    output_dir: Path
):
    """Generate all tables."""
    
    print("\nGenerating tables...")
    
    # Main results
    if summary_csv.exists():
        summary_df = pd.read_csv(summary_csv)
        create_main_results_table(summary_df, output_dir)
    
    # Statistical tests
    if stat_csv.exists():
        stat_df = pd.read_csv(stat_csv)
        create_statistical_tests_table(stat_df, output_dir)
    
    # Runtime
    if results_csv.exists():
        results_df = pd.read_csv(results_csv)
        create_runtime_table(results_df, output_dir)
    
    print("Tables complete!")


if __name__ == '__main__':
    generate_all_tables(
        Path('results/processed/all_results.csv'),
        Path('results/processed/summary_statistics.csv'),
        Path('results/processed/statistical_tests.csv'),
        Path('results/tables')
    )
