"""
Unit tests for PCGrad implementation.

Tests:
1. Gradient projection correctness
2. Conflict resolution (opposing gradients → orthogonal)
3. No change for aligned gradients
4. Multi-task gradient surgery
5. Integration with network training
"""
import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.methods.pcgrad import project_gradient, pcgrad_surgery, apply_pcgrad_update
from src.methods.pcgrad_trainer import compute_per_task_gradients, apply_pcgrad_to_shared_params, train_network_pcgrad
from src.models.multitask_network import MultiTaskNetwork, TaskConfig


def test_gradient_projection():
    """Test projection of one gradient onto another."""
    print("Test 1: Gradient Projection")
    
    # Test orthogonal vectors (projection should be zero)
    g_i = np.array([1.0, 0.0])
    g_j = np.array([0.0, 1.0])
    proj = project_gradient(g_i, g_j)
    assert np.allclose(proj, [0.0, 0.0]), f"Orthogonal projection failed: {proj}"
    print("  ✓ Orthogonal projection = 0")
    
    # Test parallel vectors (projection should equal g_i)
    g_i = np.array([1.0, 0.0])
    g_j = np.array([2.0, 0.0])
    proj = project_gradient(g_i, g_j)
    expected = g_i  # proj = (g_i·g_j / ||g_j||²) * g_j = (2/4)*[2,0] = [1,0]
    assert np.allclose(proj, expected), f"Parallel projection failed: {proj} vs {expected}"
    print("  ✓ Parallel projection correct")
    
    # Test 45-degree angle
    g_i = np.array([1.0, 0.0])
    g_j = np.array([1.0, 1.0])
    proj = project_gradient(g_i, g_j)
    expected = (1.0 / 2.0) * np.array([1.0, 1.0])  # (1/2)*[1,1] = [0.5, 0.5]
    assert np.allclose(proj, expected), f"45-degree projection failed: {proj} vs {expected}"
    print("  ✓ 45-degree projection correct")
    
    print()


def test_conflict_resolution():
    """Test that PCGrad removes conflicting components."""
    print("Test 2: Conflict Resolution")
    
    # Complete opposition → should zero out
    g1 = np.array([1.0, 0.0])
    g2 = np.array([-1.0, 0.0])
    modified = pcgrad_surgery([g1, g2])
    
    assert np.allclose(modified[0], [0.0, 0.0]), f"g1 not zeroed: {modified[0]}"
    assert np.allclose(modified[1], [0.0, 0.0]), f"g2 not zeroed: {modified[1]}"
    print("  ✓ Complete opposition → both gradients zeroed")
    
    # Partial conflict
    g1 = np.array([1.0, 1.0])
    g2 = np.array([-1.0, 1.0])
    
    # Verify conflict exists
    dot_before = np.dot(g1, g2)
    # dot = 1*(-1) + 1*1 = -1 + 1 = 0, so not actually conflicting
    # Let's use a clearer example
    g1 = np.array([1.0, 0.5])
    g2 = np.array([-1.0, 0.3])
    dot_before = np.dot(g1, g2)  # -1.0 + 0.15 = -0.85 < 0
    
    modified = pcgrad_surgery([g1, g2])
    
    # After surgery, dot product should be non-negative
    dot_after = np.dot(modified[0], modified[1])
    
    assert dot_before < 0, f"Test setup: should start with conflict, got {dot_before}"
    assert dot_after >= -1e-10, f"Conflict not resolved: dot={dot_after}"
    print(f"  ✓ Partial conflict resolved: dot {dot_before:.2f} → {dot_after:.2f}")
    
    print()


def test_aligned_gradients():
    """Test that aligned gradients remain unchanged."""
    print("Test 3: Aligned Gradients (No Change)")
    
    g1 = np.array([1.0, 0.0])
    g2 = np.array([1.0, 0.0])
    modified = pcgrad_surgery([g1, g2])
    
    assert np.allclose(modified[0], g1), f"Aligned g1 changed: {modified[0]}"
    assert np.allclose(modified[1], g2), f"Aligned g2 changed: {modified[1]}"
    print("  ✓ Aligned gradients unchanged")
    
    # Positive dot product but not identical
    g1 = np.array([1.0, 0.0])
    g2 = np.array([0.5, 0.5])
    modified = pcgrad_surgery([g1, g2])
    
    dot_before = np.dot(g1, g2)
    dot_after = np.dot(modified[0], modified[1])
    
    assert dot_before > 0, "Test setup: should be aligned"
    assert dot_after > 0, f"Positive dot became negative: {dot_after}"
    print(f"  ✓ Positive dot maintained: {dot_before:.2f} → {dot_after:.2f}")
    
    print()


def test_multi_task_surgery():
    """Test PCGrad with 3+ tasks."""
    print("Test 4: Multi-Task Surgery (3 tasks)")
    
    g1 = np.array([1.0, 0.0, 0.0])
    g2 = np.array([0.0, 1.0, 0.0])
    g3 = np.array([-0.5, -0.5, 0.0])
    
    modified = pcgrad_surgery([g1, g2, g3])
    
    # Check conflicts resolved
    dot_12_before = np.dot(g1, g2)
    dot_13_before = np.dot(g1, g3)
    dot_23_before = np.dot(g2, g3)
    
    dot_12_after = np.dot(modified[0], modified[1])
    dot_13_after = np.dot(modified[0], modified[2])
    dot_23_after = np.dot(modified[1], modified[2])
    
    print(f"  g1·g2: {dot_12_before:.2f} → {dot_12_after:.2f}")
    print(f"  g1·g3: {dot_13_before:.2f} → {dot_13_after:.2f} (conflict resolved)")
    print(f"  g2·g3: {dot_23_before:.2f} → {dot_23_after:.2f} (conflict resolved)")
    
    assert dot_13_after >= -1e-10, f"g1-g3 conflict not resolved: {dot_13_after}"
    assert dot_23_after >= -1e-10, f"g2-g3 conflict not resolved: {dot_23_after}"
    print("  ✓ All conflicts resolved")
    
    print()


def test_network_integration():
    """Test PCGrad integration with multitask network."""
    print("Test 5: Network Integration")
    
    # Create 2-task network
    rng = np.random.Generator(np.random.PCG64(42))
    task_configs = [
        TaskConfig(name='task0', type='regression', output_dim=1),
        TaskConfig(name='task1', type='regression', output_dim=1)
    ]
    
    network = MultiTaskNetwork(
        input_dim=5,
        hidden_dim=8,
        task_configs=task_configs,
        rng=rng
    )
    
    # Generate synthetic data
    X_train = rng.standard_normal((50, 5))
    y_train_list = [
        rng.standard_normal(50),
        rng.standard_normal(50)
    ]
    
    # Compute per-task gradients
    per_task_grads = compute_per_task_gradients(network, X_train, y_train_list)
    
    assert len(per_task_grads) == 2, "Should have 2 task gradients"
    assert 'W_shared' in per_task_grads[0], "Should have shared layer gradient"
    assert 'W_task_0' in per_task_grads[0], "Should have task 0 gradient"
    assert 'W_task_1' in per_task_grads[1], "Should have task 1 gradient"
    print("  ✓ Per-task gradients computed")
    
    # Apply PCGrad surgery
    combined = apply_pcgrad_to_shared_params(per_task_grads)
    
    assert 'W_shared' in combined, "Should have combined shared gradient"
    assert 'W_task_0' in combined, "Should have task 0 gradient"
    assert 'W_task_1' in combined, "Should have task 1 gradient"
    print("  ✓ PCGrad surgery applied to shared params")
    
    # Train for a few steps
    uniform_weights = np.ones(2) / 2
    loss_before, _ = network.compute_loss(X_train, y_train_list, uniform_weights)
    
    rng_train = np.random.Generator(np.random.PCG64(123))
    train_network_pcgrad(network, X_train, y_train_list, num_steps=10, lr=0.01, rng=rng_train)
    
    loss_after, _ = network.compute_loss(X_train, y_train_list, uniform_weights)
    
    assert loss_after < loss_before, f"Loss should decrease: {loss_before:.4f} → {loss_after:.4f}"
    print(f"  ✓ Training reduces loss: {loss_before:.4f} → {loss_after:.4f}")
    
    print()


def test_parameter_update():
    """Test applying PCGrad update to parameters."""
    print("Test 6: Parameter Update")
    
    params = np.array([1.0, 2.0, 3.0])
    
    # Two gradients pointing in same direction
    g1 = np.array([1.0, 0.0, 0.0])
    g2 = np.array([1.0, 0.0, 0.0])
    
    updated = apply_pcgrad_update(params, [g1, g2], learning_rate=0.1)
    
    # Should move in gradient direction: params - lr * mean(grads)
    expected = params - 0.1 * np.array([1.0, 0.0, 0.0])
    assert np.allclose(updated, expected), f"Update failed: {updated} vs {expected}"
    print("  ✓ Parameter update correct (aligned gradients)")
    
    # Two opposing gradients
    g1 = np.array([1.0, 0.0, 0.0])
    g2 = np.array([-1.0, 0.0, 0.0])
    
    updated = apply_pcgrad_update(params, [g1, g2], learning_rate=0.1)
    
    # After surgery, gradients zero out, so params shouldn't change much
    # (except for numerical precision in averaging)
    assert np.allclose(updated, params, atol=1e-6), f"Opposing gradients should cancel: {updated} vs {params}"
    print("  ✓ Parameter update correct (opposing gradients cancel)")
    
    print()


def run_all_tests():
    """Run all PCGrad tests."""
    print("="*80)
    print("PCGRAD UNIT TESTS")
    print("="*80)
    print()
    
    test_gradient_projection()
    test_conflict_resolution()
    test_aligned_gradients()
    test_multi_task_surgery()
    test_network_integration()
    test_parameter_update()
    
    print("="*80)
    print("ALL TESTS PASSED ✓")
    print("="*80)


if __name__ == "__main__":
    run_all_tests()
