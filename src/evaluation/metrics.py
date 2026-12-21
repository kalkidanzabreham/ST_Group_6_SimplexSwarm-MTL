"""
Metrics for multi-task learning evaluation.
"""

import numpy as np
from typing import List, Dict
import sys
sys.path.append('../..')
from src.models.multitask_network import MultiTaskNetwork, TaskConfig


def compute_classification_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Classification error rate = 1 - accuracy."""
    return 1.0 - np.mean(y_true == y_pred)


def compute_normalized_mse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline_variance: float
) -> float:
    """
    Normalized MSE = MSE / baseline_variance
    
    baseline_variance is the variance of training targets (mean predictor MSE)
    """
    mse = np.mean((y_true - y_pred) ** 2)
    return mse / (baseline_variance + 1e-10)


def evaluate_network(
    network: MultiTaskNetwork,
    X: np.ndarray,
    y_list: List[np.ndarray],
    baseline_variances: List[float] = None
) -> List[float]:
    """
    Evaluate network on dataset.
    
    Args:
        network: Trained network
        X: Input data
        y_list: List of targets
        baseline_variances: For regression tasks, baseline variances
        
    Returns:
        List of metrics (error rate for classification, normalized MSE for regression)
    """
    predictions = network.predict(X)
    metrics = []
    
    for i, task_config in enumerate(network.task_configs):
        y_true = y_list[i]
        y_pred = predictions[i]
        
        if task_config.type in ['classification', 'binary_classification']:
            metric = compute_classification_error(y_true, y_pred)
        elif task_config.type == 'regression':
            if baseline_variances is not None and baseline_variances[i] is not None:
                metric = compute_normalized_mse(y_true, y_pred, baseline_variances[i])
            else:
                # Raw MSE if baseline not provided
                metric = np.mean((y_true - y_pred) ** 2)
        
        metrics.append(metric)
    
    return metrics


def compute_multitask_gain(
    test_metrics: List[float],
    single_task_metrics: List[float]
) -> float:
    """
    Compute multi-task gain.
    
    Δ_m = (100/K) * Σ [(M_k_test - M_k_single) / M_k_single]
    
    Lower is better. Positive = worse than single-task baseline.
    
    Args:
        test_metrics: Multi-task model test metrics
        single_task_metrics: Single-task reference metrics
        
    Returns:
        Multi-task gain (percentage)
    """
    K = len(test_metrics)
    relative_changes = []
    
    for m_test, m_single in zip(test_metrics, single_task_metrics):
        relative_change = (m_test - m_single) / (m_single + 1e-10)
        relative_changes.append(relative_change)
    
    delta_m = (100.0 / K) * sum(relative_changes)
    return delta_m


def compute_baseline_variances(y_train_list: List[np.ndarray], task_configs: List[TaskConfig]) -> List[float]:
    """
    Compute baseline variances for regression tasks.
    
    For classification tasks, returns None.
    For regression tasks, returns variance of training targets (mean predictor MSE).
    """
    variances = []
    for i, task_config in enumerate(task_configs):
        if task_config.type == 'regression':
            var = np.var(y_train_list[i])
            variances.append(var)
        else:
            variances.append(None)
    return variances
