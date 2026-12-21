"""MGDA-UB: Multiple Gradient Descent Algorithm - Upper Bound."""
import numpy as np
from typing import Dict, List
import sys
sys.path.append('..')
from src.models.multitask_network import MultiTaskNetwork


def solve_min_norm_dual(grads: np.ndarray, max_iter: int = 40) -> np.ndarray:
    """
    Solve min-norm problem in dual space using Frank-Wolfe.
    
    Args:
        grads: Matrix of gradients (K, d)
        max_iter: Frank-Wolfe iterations
        
    Returns:
        Barycentric coordinates (task weights)
    """
    K = grads.shape[0]
    
    # Compute Gram matrix
    G = grads @ grads.T
    
    # Initialize alpha uniformly
    alpha = np.ones(K) / K
    
    for _ in range(max_iter):
        # Gradient of dual objective
        grad = G @ alpha
        
        # Find vertex (best pure strategy)
        i_star = np.argmin(grad)
        
        # Direction
        d = np.zeros(K)
        d[i_star] = 1.0
        d = d - alpha
        
        # Line search
        g_d = grad @ d
        G_d = G @ d
        d_G_d = d @ G_d
        
        if d_G_d > 1e-10:
            step_size = min(1.0, -g_d / d_G_d)
        else:
            step_size = 0.0
        
        # Update
        alpha = alpha + step_size * d
        
        # Early stopping if converged
        if np.abs(step_size) < 1e-8:
            break
    
    return alpha


def train_with_mgda(
    network: MultiTaskNetwork,
    X_train: np.ndarray,
    y_train_list: List[np.ndarray],
    num_steps: int = 50,
    lr: float = 0.02,
    max_fw_iter: int = 40
) -> Dict:
    """
    Train with MGDA-UB.
    
    Computes task weights by solving min-norm problem over task gradients.
    """
    K = network.num_tasks
    
    from src.models.multitask_network import AdamOptimizer
    optimizer = AdamOptimizer(network.params, lr=lr)
    
    history = {'total_loss': [], 'task_weights': []}
    
    for step in range(num_steps):
        # Collect gradients for each task on shared layer
        task_grads = []
        
        for i in range(K):
            w_i = np.zeros(K)
            w_i[i] = 1.0
            grads_i = network.backward(X_train, y_train_list, w_i)
            # Use shared layer gradient
            g = grads_i['W_shared'].flatten()
            task_grads.append(g)
        
        task_grads = np.array(task_grads)  # (K, d)
        
        # Solve min-norm problem
        alpha = solve_min_norm_dual(task_grads, max_fw_iter)
        
        # Compute weighted loss and update
        total_loss, _ = network.compute_loss(X_train, y_train_list, alpha)
        grads = network.backward(X_train, y_train_list, alpha)
        optimizer.step(network.params, grads)
        
        # Record
        history['total_loss'].append(total_loss)
        history['task_weights'].append(alpha.copy())
    
    # Return final weights (average over last few steps)
    final_weights = np.mean(history['task_weights'][-10:], axis=0)
    final_weights = final_weights / final_weights.sum()  # Normalize
    
    return {'weights': final_weights, 'history': history}
