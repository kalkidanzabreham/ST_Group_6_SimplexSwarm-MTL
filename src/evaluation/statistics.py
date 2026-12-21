"""Statistical testing and analysis."""
import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Dict, Tuple


def paired_wilcoxon_test(
    simplexswarm_values: np.ndarray,
    baseline_values: np.ndarray
) -> Dict:
    """
    Two-sided paired Wilcoxon signed-rank test.
    
    Returns:
        Dictionary with statistic, p-value, and win rate
    """
    # Wilcoxon test
    statistic, p_value = stats.wilcoxon(
        simplexswarm_values,
        baseline_values,
        alternative='two-sided',
        zero_method='wilcox'
    )
    
    # Win rate: percentage where simplexswarm < baseline
    win_rate = np.mean(simplexswarm_values < baseline_values) * 100
    
    # Effect size metrics
    median_diff = np.median(simplexswarm_values - baseline_values)
    mean_diff = np.mean(simplexswarm_values - baseline_values)
    
    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'win_rate': float(win_rate),
        'median_diff': float(median_diff),
        'mean_diff': float(mean_diff)
    }


def holm_bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[Tuple[float, float, bool]]:
    """
    Apply Holm-Bonferroni correction.
    
    Args:
        p_values: List of raw p-values
        alpha: Significance level
        
    Returns:
        List of (raw_p, adjusted_alpha, is_significant)
    """
    n = len(p_values)
    
    # Sort p-values with original indices
    indexed_p = [(i, p) for i, p in enumerate(p_values)]
    indexed_p.sort(key=lambda x: x[1])
    
    # Apply Holm correction
    results = [None] * n
    
    for rank, (orig_idx, p) in enumerate(indexed_p):
        adjusted_alpha = alpha / (n - rank)
        is_significant = p < adjusted_alpha
        results[orig_idx] = (p, adjusted_alpha, is_significant)
        
        # Early stopping: if this test fails, all remaining fail
        if not is_significant:
            for remaining_rank in range(rank + 1, n):
                remaining_idx = indexed_p[remaining_rank][0]
                remaining_p = indexed_p[remaining_rank][1]
                results[remaining_idx] = (remaining_p, adjusted_alpha, False)
            break
    
    return results


def compute_benchmark_statistics(
    results_df: pd.DataFrame,
    benchmark_name: str,
    methods: List[str]
) -> pd.DataFrame:
    """
    Compute statistical comparisons for one benchmark.
    
    SimplexSwarm vs each baseline method.
    """
    # Filter to this benchmark
    bench_df = results_df[results_df['benchmark'] == benchmark_name]
    
    # Get SimplexSwarm results
    ss_df = bench_df[bench_df['method'] == 'simplexswarm'].sort_values('seed')
    ss_values = ss_df['delta_m'].values
    
    # Compare against each baseline
    comparisons = []
    p_values = []
    
    baseline_methods = [m for m in methods if m != 'simplexswarm']
    
    for method in baseline_methods:
        method_df = bench_df[bench_df['method'] == method].sort_values('seed')
        
        if len(method_df) == len(ss_df):
            method_values = method_df['delta_m'].values
            
            test_result = paired_wilcoxon_test(ss_values, method_values)
            
            comparisons.append({
                'benchmark': benchmark_name,
                'method': method,
                'simplexswarm_mean': float(np.mean(ss_values)),
                'baseline_mean': float(np.mean(method_values)),
                'mean_diff': test_result['mean_diff'],
                'median_diff': test_result['median_diff'],
                'win_rate': test_result['win_rate'],
                'raw_p_value': test_result['p_value'],
                'statistic': test_result['statistic']
            })
            
            p_values.append(test_result['p_value'])
        else:
            print(f"Warning: Seed mismatch for {benchmark_name} {method}")
    
    # Apply Holm correction
    if p_values:
        holm_results = holm_bonferroni_correction(p_values)
        
        for i, comp in enumerate(comparisons):
            raw_p, adj_alpha, is_sig = holm_results[i]
            comp['adjusted_alpha'] = adj_alpha
            comp['is_significant'] = is_sig
    
    return pd.DataFrame(comparisons)


def generate_summary_statistics(results_df: pd.DataFrame) -> pd.DataFrame:
    """Generate summary statistics by benchmark and method."""
    summary = results_df.groupby(['benchmark', 'method'])['delta_m'].agg([
        ('mean', 'mean'),
        ('std', 'std'),
        ('median', 'median'),
        ('min', 'min'),
        ('max', 'max'),
        ('count', 'count')
    ]).reset_index()
    
    return summary
