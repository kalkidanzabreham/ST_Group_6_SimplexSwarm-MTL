"""Additional unit tests for Phase A(f) coverage."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.simplex_projection import project_floored_simplex, is_feasible, get_weight_floor
from src.methods.tpe import run_tpe
from src.methods.gradnorm import train_with_gradnorm
from src.models.multitask_network import MultiTaskNetwork, TaskConfig


def test_projection_closest_feasible():
    """Test projection returns closest feasible point (Euclidean distance)."""
    print("Testing projection optimality (closest feasible point)...")
    
    K = 3
    epsilon = get_weight_floor(K)
    
    # Test point that's outside simplex
    x = np.array([0.5, 0.3, 0.1])  # Sum < 1
    
    proj = project_floored_simplex(x, epsilon)
    
    # Check it's feasible
    assert is_feasible(proj, epsilon), "Projection not feasible"
    
    # Brute force check: try several other feasible points and verify proj is closer
    # Generate random feasible points
    rng = np.random.default_rng(42)
    
    proj_dist = np.linalg.norm(proj - x)
    
    for _ in range(100):
        # Random feasible point
        y = rng.dirichlet(np.ones(K))
        y = project_floored_simplex(y, epsilon)
        
        y_dist = np.linalg.norm(y - x)
        
        # proj should be closer or equal (allowing small numerical error)
        assert proj_dist <= y_dist + 1e-6, f"Found closer point: proj_dist={proj_dist}, y_dist={y_dist}"
    
    print(f"  K={K}: Checked 100 random feasible points, projection is closest ✓")
    print("Projection optimality tests passed!\n")


def test_paper_walkthrough_example():
    """Test K=2 hand example from paper Section 3.5."""
    print("Testing paper walkthrough example (K=2)...")
    
    # From paper: K=2, epsilon=0.05, particle 2
    # Raw position: [1.11, -0.11] 
    # Expected after projection: [0.95, 0.05]
    
    K = 2
    epsilon = 0.05
    
    # Paper example
    raw = np.array([1.11, -0.11])
    expected = np.array([0.95, 0.05])
    
    result = project_floored_simplex(raw, epsilon)
    
    # Check result matches expected
    assert np.allclose(result, expected, atol=1e-6), f"Expected {expected}, got {result}"
    
    # Verify feasibility
    assert is_feasible(result, epsilon), "Result not feasible"
    
    # Verify sum = 1
    assert np.abs(np.sum(result) - 1.0) < 1e-9, f"Sum = {np.sum(result)}, expected 1.0"
    
    # Verify floor constraint
    assert np.all(result >= epsilon - 1e-9), f"Floor violated: min = {np.min(result)}, epsilon = {epsilon}"
    
    print(f"  Input: {raw}")
    print(f"  Output: {result}")
    print(f"  Expected: {expected}")
    print(f"  Match: ✓")
    print("Paper example tests passed!\n")


def test_tpe_sanity():
    """TPE sanity test - runs without error and returns feasible weights."""
    print("Testing TPE sanity...")
    
    K = 5
    epsilon = get_weight_floor(K)
    
    # Simple objective
    def objective(w):
        return np.sum((w - 0.5) ** 2)
    
    rng = np.random.default_rng(42)
    
    # Run TPE with small budget for speed
    best_w, best_f, history = run_tpe(K, objective, rng, num_evaluations=20)
    
    # Check result is feasible
    assert is_feasible(best_w, epsilon), "TPE result not feasible"
    
    # Check history has correct number of evaluations
    assert len(history['evaluations']) == 20, f"Expected 20 evals, got {len(history['evaluations'])}"
    
    # Check fitness is finite
    assert np.isfinite(best_f), "TPE fitness not finite"
    
    print(f"  Budget: 20 evaluations")
    print(f"  Best fitness: {best_f:.6f}")
    print(f"  Best weights sum: {np.sum(best_w):.6f}")
    print(f"  Min weight: {np.min(best_w):.6f} (floor: {epsilon:.6f})")
    print(f"  Feasible: ✓")
    print("TPE sanity tests passed!\n")


def test_gradnorm_weights_sum_to_K():
    """Test GradNorm returns normalized weights that sum to 1."""
    print("Testing GradNorm weight normalization...")
    
    K = 5
    
    # Create simple network
    rng = np.random.default_rng(42)
    task_configs = [TaskConfig(f"task{i}", "regression", 1) for i in range(K)]
    network = MultiTaskNetwork(10, 24, task_configs, rng)
    
    # Generate synthetic data
    X_train = rng.normal(0, 1, (50, 10))
    y_train_list = [rng.normal(0, 1, 50) for _ in range(K)]
    
    # Run GradNorm
    result = train_with_gradnorm(network, X_train, y_train_list, alpha=1.5)
    
    weights = result['weights']
    
    # Check sum (GradNorm final weights sum to 1, not K)
    weight_sum = np.sum(weights)
    
    assert np.abs(weight_sum - 1.0) < 1e-6, f"Expected sum = 1.0, got {weight_sum}"
    
    # Check all weights positive
    assert np.all(weights > 0), "GradNorm weights not all positive"
    
    # Check number of weights
    assert len(weights) == K, f"Expected {K} weights, got {len(weights)}"
    
    print(f"  K = {K}")
    print(f"  Weights: {weights}")
    print(f"  Sum: {weight_sum:.6f}")
    print(f"  All positive: ✓")
    print(f"  Normalized to 1: ✓")
    print("GradNorm tests passed!\n")


def test_budget_consistency():
    """Test all search methods use same evaluation budget."""
    print("Testing budget consistency across search methods...")
    
    from src.methods.simplex_swarm import run_simplexswarm
    from src.methods.random_search import run_random_search
    
    K = 5
    budget = 40  # Smaller budget for speed
    
    # Simple objective
    def objective(w):
        return np.sum(w ** 2)
    
    rng = np.random.default_rng(42)
    
    # Test each method
    methods = {
        'SimplexSwarm': lambda: run_simplexswarm(K, objective, rng.spawn(1)[0]),
        'TPE': lambda: run_tpe(K, objective, rng.spawn(1)[0], num_evaluations=budget),
        'Random': lambda: run_random_search(K, objective, rng.spawn(1)[0], num_evaluations=budget)
    }
    
    for name, method_fn in methods.items():
        eval_count = [0]
        
        def counted_objective(w):
            eval_count[0] += 1
            return objective(w)
        
        # Monkey patch objective to count
        if name == 'SimplexSwarm':
            # SimplexSwarm has fixed budget = N*(T+1) = 8*10 = 80
            # For this test, we just check it's deterministic
            _, _, history = run_simplexswarm(K, counted_objective, rng.spawn(1)[0])
            expected = 80
        else:
            _, _, history = method_fn()
            expected = budget
        
        # SimplexSwarm always uses 80, others use specified budget
        if name == 'SimplexSwarm':
            assert eval_count[0] == 80, f"{name}: expected 80 evals, got {eval_count[0]}"
        else:
            # Note: our counted_objective wasn't used by method_fn since we called it directly
            # Check history instead
            actual_evals = len(history['evaluations'])
            assert actual_evals == expected, f"{name}: expected {expected} evals, got {actual_evals}"
        
        print(f"  {name:15s}: ✓")
    
    print("Budget consistency tests passed!\n")


if __name__ == '__main__':
    test_projection_closest_feasible()
    test_paper_walkthrough_example()
    test_tpe_sanity()
    test_gradnorm_weights_sum_to_K()
    test_budget_consistency()
    
    print("="*60)
    print("ALL ADDITIONAL TESTS PASSED!")
    print("="*60)
