"""GradNorm (Chen et al. 2018)."""
import numpy as np
from typing import Dict, List
import sys
sys.path.append('..')
from src.models.multitask_network import MultiTaskNetwork


def train_with_gradnorm(
    network: MultiTaskNetwork,
    X_train: np.ndarray,
    y_train_list: List[np.ndarray],
    num_steps: int = 50,
    lr: float = 0.02,
    lr_weights: float = 0.025,
    alpha: float = 1.5
) -> Dict:
    """
    Train with GradNorm.
    
    Dynamically balances gradient magnitudes across tasks.
    """
    K = network.num_tasks
    
    # Initialize task weights (will sum to K during training)
    task_weights = np.ones(K)
    
    # Track initial losses
    _, initial_losses = network.compute_loss(X_train, y_train_list, np.ones(K) / K)
    initial_losses = initial_losses.copy()
    
    # Adam for network
    from src.models.multitask_network import AdamOptimizer
    optimizer = AdamOptimizer(network.params, lr=lr)
    
    # Adam for task weights
    m_w = np.zeros(K)
    v_w = np.zeros(K)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    
    history = {'total_loss': [], 'task_weights': [], 'grad_norms': []}
    
    for step in range(num_steps):
        # Normalize weights to sum to K
        w_normalized = K * task_weights / task_weights.sum()
        
        # Compute losses
        _, task_losses = network.compute_loss(X_train, y_train_list, w_normalized / K)
        
        # Compute gradients for shared layer
        grads = network.backward(X_train, y_train_list, w_normalized / K)
        
        # Compute gradient norms for shared layer
        grad_norms = np.zeros(K)
        for i in range(K):
            # Compute gradient of task i alone
            w_i = np.zeros(K)
            w_i[i] = 1.0
            grads_i = network.backward(X_train, y_train_list, w_i)
            grad_norm = np.linalg.norm(grads_i['W_shared'])
            grad_norms[i] = grad_norm
        
        # Compute inverse training rates
        r_i = task_losses / (initial_losses + 1e-10)
        
        # Target gradient norms
        mean_grad_norm = np.mean(grad_norms)
        mean_r = np.mean(r_i)
        target_grad_norms = mean_grad_norm * (r_i / (mean_r + 1e-10)) ** alpha
        
        # GradNorm loss gradient w.r.t. weights
        grad_w = grad_norms - target_grad_norms
        
        # Update task weights with Adam
        m_w = beta1 * m_w + (1 - beta1) * grad_w
        v_w = beta2 * v_w + (1 - beta2) * (grad_w ** 2)
        m_hat = m_w / (1 - beta1 ** (step + 1))
        v_hat = v_w / (1 - beta2 ** (step + 1))
        task_weights -= lr_weights * m_hat / (np.sqrt(v_hat) + eps)
        task_weights = np.maximum(task_weights, 1e-8)  # Keep positive
        
        # Update network with current weights
        optimizer.step(network.params, grads)
        
        # Record
        total_loss = np.sum(w_normalized * task_losses / K)
        history['total_loss'].append(total_loss)
        history['task_weights'].append(task_weights.copy())
        history['grad_norms'].append(grad_norms.copy())
    
    # Final weights normalized to sum to 1
    final_weights = task_weights / task_weights.sum()
    
    return {'weights': final_weights, 'history': history}
