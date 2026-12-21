"""Uncertainty weighting (Kendall et al. 2018)."""
import numpy as np
from typing import Dict, List
import sys
sys.path.append('..')
from src.models.multitask_network import MultiTaskNetwork


def train_with_uncertainty_weighting(
    network: MultiTaskNetwork,
    X_train: np.ndarray,
    y_train_list: List[np.ndarray],
    num_steps: int = 50,
    lr: float = 0.02,
    lr_log_vars: float = 0.02
) -> Dict:
    """
    Train with learnable task uncertainties.
    
    Loss: L = Σ_k [L_k / (2σ_k²) + log(σ_k²) / 2]
    Weights: w_k = 1 / (2σ_k²), normalized
    """
    K = network.num_tasks
    
    # Initialize log-variances
    log_vars = np.zeros(K)
    
    # Adam state for log_vars
    m_log_vars = np.zeros(K)
    v_log_vars = np.zeros(K)
    
    # Adam state for network params
    from src.models.multitask_network import AdamOptimizer
    optimizer = AdamOptimizer(network.params, lr=lr)
    
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    
    history = {'total_loss': [], 'log_vars': [], 'task_weights': []}
    
    for step in range(num_steps):
        # Compute task losses
        hidden, outputs = network.forward(X_train)
        task_losses = np.zeros(K)
        
        for i, task_config in enumerate(network.task_configs):
            y_true = y_train_list[i]
            y_pred = outputs[i]
            
            if task_config.type == 'classification':
                exp_scores = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
                probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
                n = len(y_true)
                log_probs = -np.log(probs[np.arange(n), y_true] + 1e-10)
                task_losses[i] = np.mean(log_probs)
            elif task_config.type == 'binary_classification':
                probs = 1 / (1 + np.exp(-y_pred.squeeze()))
                bce = -(y_true * np.log(probs + 1e-10) + (1 - y_true) * np.log(1 - probs + 1e-10))
                task_losses[i] = np.mean(bce)
            elif task_config.type == 'regression':
                task_losses[i] = np.mean((y_pred.squeeze() - y_true) ** 2)
        
        # Compute uncertainties
        sigmas_sq = np.exp(log_vars)
        
        # Total loss with uncertainty weighting
        weighted_losses = task_losses / (2 * sigmas_sq) + log_vars / 2
        total_loss = np.sum(weighted_losses)
        
        # Gradients for log_vars
        grad_log_vars = -task_losses / (2 * sigmas_sq) + 0.5
        
        # Update log_vars with Adam
        m_log_vars = beta1 * m_log_vars + (1 - beta1) * grad_log_vars
        v_log_vars = beta2 * v_log_vars + (1 - beta2) * (grad_log_vars ** 2)
        m_hat = m_log_vars / (1 - beta1 ** (step + 1))
        v_hat = v_log_vars / (1 - beta2 ** (step + 1))
        log_vars -= lr_log_vars * m_hat / (np.sqrt(v_hat) + eps)
        
        # Compute task weights for network update
        task_weights = 1.0 / (2 * sigmas_sq)
        task_weights = task_weights / task_weights.sum()  # Normalize
        
        # Update network
        grads = network.backward(X_train, y_train_list, task_weights)
        optimizer.step(network.params, grads)
        
        # Record
        history['total_loss'].append(total_loss)
        history['log_vars'].append(log_vars.copy())
        history['task_weights'].append(task_weights.copy())
    
    # Final weights
    sigmas_sq = np.exp(log_vars)
    final_weights = 1.0 / (2 * sigmas_sq)
    final_weights = final_weights / final_weights.sum()
    
    return {'weights': final_weights, 'history': history}
