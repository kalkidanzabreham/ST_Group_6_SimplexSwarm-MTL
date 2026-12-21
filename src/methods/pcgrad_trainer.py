"""
PCGrad training for multitask networks.

Integrates PCGrad gradient surgery with the existing network architecture.
"""
import numpy as np
from typing import Dict, List, Tuple
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.multitask_network import MultiTaskNetwork, AdamOptimizer
from src.methods.pcgrad import pcgrad_surgery


def compute_per_task_gradients(
    network: MultiTaskNetwork,
    X: np.ndarray,
    y_list: List[np.ndarray]
) -> List[Dict[str, np.ndarray]]:
    """
    Compute gradients for each task independently.
    
    Args:
        network: Multitask network
        X: Input data
        y_list: List of targets per task
        
    Returns:
        List of gradient dictionaries, one per task
    """
    per_task_grads = []
    
    for i in range(network.num_tasks):
        # Create weight vector with 1.0 for task i, 0.0 for others
        task_weights = np.zeros(network.num_tasks)
        task_weights[i] = 1.0
        
        # Compute gradients for this task only
        grads = network.backward(X, y_list, task_weights)
        per_task_grads.append(grads)
    
    return per_task_grads


def apply_pcgrad_to_shared_params(
    per_task_grads: List[Dict[str, np.ndarray]],
    shared_param_names: List[str] = ['W_shared', 'b_shared']
) -> Dict[str, np.ndarray]:
    """
    Apply PCGrad surgery to shared parameters only.
    
    Task-specific parameters are averaged without surgery.
    
    Args:
        per_task_grads: List of gradient dicts per task
        shared_param_names: Names of shared parameters
        
    Returns:
        Combined gradient dict after PCGrad surgery
    """
    num_tasks = len(per_task_grads)
    combined_grads = {}
    
    # Apply PCGrad to shared parameters
    for param_name in shared_param_names:
        # Flatten each task's gradient for this parameter
        task_grads_flat = []
        original_shape = per_task_grads[0][param_name].shape
        
        for task_grads in per_task_grads:
            g_flat = task_grads[param_name].flatten()
            task_grads_flat.append(g_flat)
        
        # Apply PCGrad surgery
        modified_grads_flat = pcgrad_surgery(task_grads_flat)
        
        # Average modified gradients
        avg_grad_flat = np.mean(modified_grads_flat, axis=0)
        
        # Reshape back
        combined_grads[param_name] = avg_grad_flat.reshape(original_shape)
    
    # Average task-specific parameters without surgery
    for key in per_task_grads[0].keys():
        if key not in shared_param_names:
            # Task-specific parameter - just average
            combined_grads[key] = np.mean([g[key] for g in per_task_grads], axis=0)
    
    return combined_grads


def train_network_pcgrad(
    network: MultiTaskNetwork,
    X_train: np.ndarray,
    y_train_list: List[np.ndarray],
    num_steps: int = 50,
    lr: float = 0.02,
    rng: np.random.Generator = None
) -> Dict[str, List[float]]:
    """
    Train network with PCGrad.
    
    ORIGINAL ALGORITHM: Shuffles task order at every step (Yu et al., 2020).
    This prevents bias from fixed processing order and ensures symmetric treatment.
    
    GRADIENT AGGREGATION: Uses mean (average) of modified gradients.
    With Adam optimizer, the scale largely cancels out, but mean is more interpretable
    and matches the original paper's formulation.
    
    Args:
        network: Network to train
        X_train: Training inputs
        y_train_list: List of training targets
        num_steps: Number of optimization steps
        lr: Learning rate
        rng: Random number generator for task shuffling (REQUIRED for reproducibility)
        
    Returns:
        Training history
    """
    if rng is None:
        raise ValueError("PCGrad requires RNG for task order shuffling (original algorithm)")
    
    optimizer = AdamOptimizer(network.params, lr=lr)
    
    # Equal weights for loss tracking
    uniform_weights = np.ones(network.num_tasks) / network.num_tasks
    
    history = {
        'total_loss': [],
        'task_losses': [[] for _ in range(network.num_tasks)]
    }
    
    for step in range(num_steps):
        # Shuffle task order at every step (original PCGrad algorithm)
        # This ensures no bias from fixed processing order
        task_order = rng.permutation(network.num_tasks)
        
        # Compute per-task gradients
        per_task_grads = compute_per_task_gradients(network, X_train, y_train_list)
        
        # Reorder gradients according to shuffled order for surgery
        reordered_grads = [per_task_grads[i] for i in task_order]
        
        # Apply PCGrad surgery with shuffled order
        combined_grads = apply_pcgrad_to_shared_params(reordered_grads)
        
        # Update parameters
        optimizer.step(network.params, combined_grads)
        
        # Compute loss for tracking (uniform weights)
        total_loss, task_losses = network.compute_loss(X_train, y_train_list, uniform_weights)
        
        history['total_loss'].append(total_loss)
        for i, loss in enumerate(task_losses):
            history['task_losses'][i].append(loss)
    
    return history


if __name__ == "__main__":
    # Unit test
    print("Testing PCGrad trainer...")
    print()
    
    from src.models.multitask_network import MultiTaskNetwork, TaskConfig
    
    # Create simple 2-task network
    rng = np.random.Generator(np.random.PCG64(0))
    
    task_configs = [
        TaskConfig(name='task0', type='regression', output_dim=1),
        TaskConfig(name='task1', type='regression', output_dim=1)
    ]
    
    network = MultiTaskNetwork(
        input_dim=5,
        hidden_dim=10,
        task_configs=task_configs,
        rng=rng
    )
    
    # Generate synthetic data
    X_train = rng.standard_normal((100, 5))
    y_train_list = [
        rng.standard_normal(100),
        rng.standard_normal(100)
    ]
    
    # Train with PCGrad
    print("Training with PCGrad (5 steps)...")
    history = train_network_pcgrad(network, X_train, y_train_list, num_steps=5, lr=0.01, rng=rng)
    
    print(f"Initial loss: {history['total_loss'][0]:.4f}")
    print(f"Final loss: {history['total_loss'][-1]:.4f}")
    print(f"Task 0 losses: {[f'{l:.4f}' for l in history['task_losses'][0]]}")
    print(f"Task 1 losses: {[f'{l:.4f}' for l in history['task_losses'][1]]}")
    
    if history['total_loss'][-1] < history['total_loss'][0]:
        print("\n✓ Loss decreased - PCGrad training works!")
    else:
        print("\n✗ Loss did not decrease")
