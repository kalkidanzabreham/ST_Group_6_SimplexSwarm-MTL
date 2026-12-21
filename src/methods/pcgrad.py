"""
PCGrad: Project Conflicting Gradients

Implementation from scratch based on:
Yu et al., "Gradient Surgery for Multi-Task Learning" (2020)

Algorithm:
  For each task i:
    1. Compute gradient g_i
    2. For each other task j ≠ i:
        if g_i · g_j < 0:  # conflicting
            g_i = g_i - proj_{g_j}(g_i)
            where proj_{g_j}(g_i) = ((g_i · g_j) / ||g_j||²) * g_j
    3. Apply modified gradient g_i to shared parameters
"""

import numpy as np
from typing import List, Tuple
import sys
sys.path.append('../..')


def project_gradient(g_i: np.ndarray, g_j: np.ndarray) -> np.ndarray:
    """
    Project g_i onto g_j.
    
    proj_{g_j}(g_i) = ((g_i · g_j) / ||g_j||²) * g_j
    
    Args:
        g_i: Gradient to project (shape: (d,))
        g_j: Gradient to project onto (shape: (d,))
        
    Returns:
        Projection of g_i onto g_j (shape: (d,))
    """
    dot_product = np.dot(g_i, g_j)
    norm_sq = np.dot(g_j, g_j)
    
    if norm_sq < 1e-10:
        return np.zeros_like(g_i)
    
    return (dot_product / norm_sq) * g_j


def pcgrad_surgery(gradients: List[np.ndarray]) -> List[np.ndarray]:
    """
    Apply PCGrad surgery to task gradients.
    
    For each task i, remove components conflicting with other tasks:
      g_i' = g_i - Σ_{j≠i, g_i·g_j<0} proj_{g_j}(g_i)
    
    Args:
        gradients: List of K task gradients, each shape (d,)
        
    Returns:
        List of K modified gradients after conflict resolution
    """
    K = len(gradients)
    modified_grads = []
    
    for i in range(K):
        g_i = gradients[i].copy()
        
        # Check conflicts with all other tasks
        for j in range(K):
            if i == j:
                continue
            
            g_j = gradients[j]
            dot_product = np.dot(g_i, g_j)
            
            # If conflicting (negative dot product), remove conflicting component
            if dot_product < 0:
                proj = project_gradient(g_i, g_j)
                g_i = g_i - proj
        
        modified_grads.append(g_i)
    
    return modified_grads


def apply_pcgrad_update(
    parameters: np.ndarray,
    task_gradients: List[np.ndarray],
    learning_rate: float
) -> np.ndarray:
    """
    Apply PCGrad update to parameters.
    
    1. Resolve gradient conflicts via PCGrad
    2. Average modified gradients
    3. Apply update: θ ← θ - lr * mean(g_i')
    
    Args:
        parameters: Current parameters (shape: (d,))
        task_gradients: List of K task gradients (each shape: (d,))
        learning_rate: Learning rate
        
    Returns:
        Updated parameters (shape: (d,))
    """
    # Apply gradient surgery
    modified_grads = pcgrad_surgery(task_gradients)
    
    # Average modified gradients
    avg_grad = np.mean(modified_grads, axis=0)
    
    # Update parameters
    updated_params = parameters - learning_rate * avg_grad
    
    return updated_params


if __name__ == "__main__":
    # Unit test
    print("Testing PCGrad implementation...")
    print()
    
    # Test 1: No conflict (aligned gradients)
    print("Test 1: Aligned gradients (no conflict)")
    g1 = np.array([1.0, 0.0])
    g2 = np.array([1.0, 0.0])
    modified = pcgrad_surgery([g1, g2])
    print(f"  Input: g1={g1}, g2={g2}")
    print(f"  Output: g1'={modified[0]}, g2'={modified[1]}")
    print(f"  Expected: No change (aligned)")
    print(f"  Pass: {np.allclose(modified[0], g1) and np.allclose(modified[1], g2)}")
    print()
    
    # Test 2: Conflict (opposing gradients)
    print("Test 2: Opposing gradients (conflict)")
    g1 = np.array([1.0, 0.0])
    g2 = np.array([-1.0, 0.0])
    modified = pcgrad_surgery([g1, g2])
    print(f"  Input: g1={g1}, g2={g2}")
    print(f"  Output: g1'={modified[0]}, g2'={modified[1]}")
    print(f"  Expected: g1'=[0,0], g2'=[0,0] (complete cancellation)")
    print(f"  Pass: {np.allclose(modified[0], [0,0]) and np.allclose(modified[1], [0,0])}")
    print()
    
    # Test 3: Partial conflict
    print("Test 3: Partial conflict")
    g1 = np.array([1.0, 1.0])
    g2 = np.array([-1.0, 1.0])
    modified = pcgrad_surgery([g1, g2])
    print(f"  Input: g1={g1}, g2={g2}")
    print(f"  Output: g1'={modified[0]}, g2'={modified[1]}")
    dot_before = np.dot(g1, g2)
    dot_after = np.dot(modified[0], modified[1])
    print(f"  Dot product before: {dot_before:.4f}")
    print(f"  Dot product after: {dot_after:.4f}")
    print(f"  Pass: {dot_after >= 0}")  # Should be non-negative after surgery
    print()
    
    # Test 4: Three tasks
    print("Test 4: Three tasks with mixed conflicts")
    g1 = np.array([1.0, 0.0, 0.0])
    g2 = np.array([0.0, 1.0, 0.0])
    g3 = np.array([-1.0, -1.0, 0.0])
    modified = pcgrad_surgery([g1, g2, g3])
    print(f"  Input: g1={g1}, g2={g2}, g3={g3}")
    print(f"  Output: g1'={modified[0]}, g2'={modified[1]}, g3'={modified[2]}")
    print(f"  g1·g2 before: {np.dot(g1,g2):.4f}, after: {np.dot(modified[0],modified[1]):.4f}")
    print(f"  g1·g3 before: {np.dot(g1,g3):.4f}, after: {np.dot(modified[0],modified[2]):.4f}")
    print(f"  g2·g3 before: {np.dot(g2,g3):.4f}, after: {np.dot(modified[1],modified[2]):.4f}")
    print()
    
    print("PCGrad tests complete!")
