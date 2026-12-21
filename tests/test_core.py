"""Essential unit tests."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.simplex_projection import project_floored_simplex, is_feasible, get_weight_floor
from src.utils.seeds import SeedManager
from src.data.digits6 import load_digits6_benchmark
from src.data.synthetic import load_synthetic_benchmark
from src.models.multitask_network import MultiTaskNetwork, TaskConfig


def test_simplex_projection():
    """Test simplex projection correctness."""
    print("Testing simplex projection...")
    
    for K in [2, 5, 6, 10, 20]:
        epsilon = get_weight_floor(K)
        
        # Random point
        x = np.random.randn(K)
        w = project_floored_simplex(x, epsilon)
        
        # Check feasibility
        assert is_feasible(w, epsilon), f"Failed feasibility for K={K}"
        
        # Check idempotence
        w2 = project_floored_simplex(w, epsilon)
        assert np.allclose(w, w2), f"Failed idempotence for K={K}"
        
        print(f"  K={K}: ✓")
    
    print("Simplex projection tests passed!\n")


def test_seed_reproducibility():
    """Test seed reproducibility."""
    print("Testing seed reproducibility...")
    
    # Same seed should give same results
    seed = 42
    
    sm1 = SeedManager(seed)
    rng1 = sm1.get_rng('test')
    vals1 = rng1.random(10)
    
    sm2 = SeedManager(seed)
    rng2 = sm2.get_rng('test')
    vals2 = rng2.random(10)
    
    assert np.allclose(vals1, vals2), "Seed reproducibility failed"
    
    print("  Reproducibility: ✓")
    print("Seed tests passed!\n")


def test_data_loading():
    """Test data loading."""
    print("Testing data loading...")
    
    # Digits-6
    data = load_digits6_benchmark(seed=0)
    assert data['num_tasks'] == 6
    assert data['input_dim'] == 64
    assert len(data['y_train_list']) == 6
    print("  Digits-6: ✓")
    
    # Synth-5
    data = load_synthetic_benchmark(5, seed=0)
    assert data['num_tasks'] == 5
    assert data['input_dim'] == 20
    print("  Synth-5: ✓")
    
    print("Data loading tests passed!\n")


def test_network_finite():
    """Test network produces finite outputs."""
    print("Testing network...")
    
    rng = np.random.default_rng(42)
    
    # Simple network
    task_configs = [
        TaskConfig("task1", "regression", 1),
        TaskConfig("task2", "regression", 1)
    ]
    
    network = MultiTaskNetwork(10, 24, task_configs, rng)
    
    # Forward pass
    X = rng.normal(0, 1, (20, 10))
    y_list = [rng.normal(0, 1, 20), rng.normal(0, 1, 20)]
    
    hidden, outputs = network.forward(X)
    assert np.all(np.isfinite(hidden)), "Non-finite hidden"
    assert all(np.all(np.isfinite(o)) for o in outputs), "Non-finite outputs"
    
    # Loss
    weights = np.array([0.5, 0.5])
    loss, task_losses = network.compute_loss(X, y_list, weights)
    assert np.isfinite(loss), "Non-finite loss"
    
    # Gradients
    grads = network.backward(X, y_list, weights)
    assert all(np.all(np.isfinite(g)) for g in grads.values()), "Non-finite gradients"
    
    print("  Network: ✓")
    print("Network tests passed!\n")


def test_simplexswarm_evaluations():
    """Test SimplexSwarm performs exactly 80 evaluations."""
    print("Testing SimplexSwarm evaluation count...")
    
    from src.methods.simplex_swarm import run_simplexswarm
    
    eval_count = 0
    
    def test_objective(w):
        nonlocal eval_count
        eval_count += 1
        return np.sum((w - 0.5) ** 2)
    
    rng = np.random.default_rng(42)
    best_w, best_f, history = run_simplexswarm(5, test_objective, rng)
    
    assert eval_count == 80, f"Expected 80 evaluations, got {eval_count}"
    assert is_feasible(best_w, get_weight_floor(5)), "Best weights not feasible"
    
    print(f"  Evaluations: {eval_count} ✓")
    print("SimplexSwarm tests passed!\n")


if __name__ == '__main__':
    test_simplex_projection()
    test_seed_reproducibility()
    test_data_loading()
    test_network_finite()
    test_simplexswarm_evaluations()
    
    print("="*60)
    print("ALL TESTS PASSED!")
    print("="*60)
