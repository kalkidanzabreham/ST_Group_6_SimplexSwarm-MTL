"""
Exact Euclidean projection onto the floored simplex.

The floored simplex is defined as:
    Ω = {w ∈ R^K : Σw_k = 1, w_k ≥ ε for all k}

where ε = floor / K is the minimum weight per task.

We use the sorting-based projection algorithm:
1. Shift point: y = x - ε
2. Project y onto standard simplex
3. Shift back: w = y_projected + ε

This is NOT approximated by clipping + renormalization.
"""

import numpy as np


def project_simplex(v: np.ndarray) -> np.ndarray:
    """
    Project vector v onto the standard probability simplex.
    
    Solves:
        min ||w - v||^2
        s.t. Σw_i = 1, w_i ≥ 0
    
    Uses the efficient sorting algorithm from:
    "Projection onto the probability simplex: An efficient algorithm with a simple proof"
    (Duchi et al., 2008)
    
    Args:
        v: Input vector of shape (K,)
        
    Returns:
        Projected vector on standard simplex
    """
    n = len(v)
    
    # Sort in descending order
    u = np.sort(v)[::-1]
    
    # Find rho (number of non-zero components)
    cssv = np.cumsum(u)
    rho = np.where(u > (cssv - 1) / np.arange(1, n + 1))[0][-1]
    
    # Compute threshold
    theta = (cssv[rho] - 1) / (rho + 1)
    
    # Project
    w = np.maximum(v - theta, 0)
    
    return w


def project_floored_simplex(x: np.ndarray, epsilon: float) -> np.ndarray:
    """
    Project vector x onto the floored simplex using exact Euclidean projection.
    
    Floored simplex: {w : Σw_k = 1, w_k ≥ ε for all k}
    
    Algorithm:
        1. Shift: y = x - ε (component-wise)
        2. Project y onto scaled simplex: {y : Σy_k = 1 - K*ε, y_k ≥ 0}
        3. Shift back: w = y_projected + ε
    
    This ensures Σw = Σ(y + ε) = Σy + K*ε = (1 - K*ε) + K*ε = 1
    
    Args:
        x: Input vector of shape (K,)
        epsilon: Floor value (ε = 0.1 / K)
        
    Returns:
        Projected vector on floored simplex
        
    Example:
        >>> x = np.array([0.5, 0.3, 0.2])
        >>> epsilon = 0.1 / 3
        >>> w = project_floored_simplex(x, epsilon)
        >>> assert abs(w.sum() - 1.0) < 1e-10
        >>> assert np.all(w >= epsilon - 1e-10)
    """
    K = len(x)
    
    # Shift to remove floor
    y = x - epsilon
    
    # Target sum for y (so that after adding back epsilon, sum = 1)
    target_sum = 1.0 - K * epsilon
    
    # Scale y to have correct target sum before projecting
    # We need to project onto {y : Σy = target_sum, y ≥ 0}
    # This is equivalent to projecting y/target_sum onto standard simplex,
    # then scaling back by target_sum
    
    if target_sum > 0:
        # Project onto scaled simplex
        y_normalized = y / target_sum
        y_proj_normalized = project_simplex(y_normalized)
        y_proj = y_proj_normalized * target_sum
    else:
        # Degenerate case: epsilon too large
        y_proj = np.zeros_like(y)
    
    # Shift back
    w = y_proj + epsilon
    
    return w


def is_feasible(w: np.ndarray, epsilon: float, tol: float = 1e-9) -> bool:
    """
    Check if weights satisfy floored simplex constraints.
    
    Args:
        w: Weight vector
        epsilon: Floor value
        tol: Numerical tolerance
        
    Returns:
        True if feasible, False otherwise
    """
    sum_constraint = abs(w.sum() - 1.0) < tol
    floor_constraint = np.all(w >= epsilon - tol)
    
    return sum_constraint and floor_constraint


def compute_penalty(w: np.ndarray, epsilon: float) -> float:
    """
    Compute constraint penalty for potentially infeasible weights.
    
    Penalty(w) = (Σw_k - 1)² + Σ max(0, ε - w_k)²
    
    Args:
        w: Weight vector
        epsilon: Floor value
        
    Returns:
        Penalty value (0 if feasible)
    """
    sum_violation = (w.sum() - 1.0) ** 2
    floor_violations = np.maximum(0, epsilon - w)
    floor_penalty = np.sum(floor_violations ** 2)
    
    return sum_violation + floor_penalty


def get_weight_floor(num_tasks: int, floor_fraction: float = 0.1) -> float:
    """
    Compute weight floor: ε = floor_fraction / K.
    
    Args:
        num_tasks: Number of tasks K
        floor_fraction: Floor fraction (default 0.1)
        
    Returns:
        Floor value epsilon
    """
    return floor_fraction / num_tasks


# Convenience functions for specific numbers of tasks

def project_floored_simplex_K(x: np.ndarray, K: int) -> np.ndarray:
    """
    Project onto floored simplex for K tasks with ε = 0.1/K.
    
    Args:
        x: Input vector of shape (K,)
        K: Number of tasks
        
    Returns:
        Projected vector
    """
    epsilon = get_weight_floor(K)
    return project_floored_simplex(x, epsilon)


if __name__ == "__main__":
    # Quick verification
    print("Testing simplex projection...")
    
    # Test 1: Standard simplex projection
    v = np.array([0.5, 0.3, 0.2])
    w = project_simplex(v)
    print(f"Standard simplex: {w}, sum={w.sum():.10f}")
    assert abs(w.sum() - 1.0) < 1e-10
    assert np.all(w >= -1e-10)
    
    # Test 2: Floored simplex projection
    K = 3
    epsilon = 0.1 / K
    x = np.array([0.5, 0.3, 0.2])
    w = project_floored_simplex(x, epsilon)
    print(f"Floored simplex: {w}, sum={w.sum():.10f}, min={w.min():.10f}, epsilon={epsilon:.10f}")
    assert is_feasible(w, epsilon)
    
    # Test 3: Idempotence
    w2 = project_floored_simplex(w, epsilon)
    print(f"Idempotent: ||w - w2|| = {np.linalg.norm(w - w2):.2e}")
    assert np.allclose(w, w2)
    
    # Test 4: Different K values
    for K in [2, 5, 6, 10, 20]:
        epsilon = 0.1 / K
        x = np.random.randn(K)
        w = project_floored_simplex(x, epsilon)
        assert is_feasible(w, epsilon), f"Failed for K={K}"
        print(f"K={K}: feasible ✓")
    
    print("\nAll projection tests passed!")
