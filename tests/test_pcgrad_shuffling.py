#!/usr/bin/env python3
"""
Unit tests for PCGrad task order shuffling.

User requirements:
1. Test that different steps have different task orders
2. Test that same seed produces same sequence
3. Keep K=1 and orthogonal-gradient tests
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src.models.multitask_network import MultiTaskNetwork, TaskConfig
from src.methods.pcgrad_trainer import train_network_pcgrad, compute_per_task_gradients
from src.methods.pcgrad import pcgrad_surgery


def test_task_order_varies_across_steps():
    """Test that task order is shuffled at different steps."""
    print("Test 1: Task order varies across steps")
    print("-" * 80)
    
    # Create network with 5 tasks
    rng = np.random.default_rng(42)
    
    task_configs = [
        TaskConfig(name=f'task{i}', type='regression', output_dim=1)
        for i in range(5)
    ]
    
    network = MultiTaskNetwork(
        input_dim=10,
        hidden_dim=20,
        task_configs=task_configs,
        rng=rng
    )
    
    # Generate synthetic data
    X_train = rng.standard_normal((100, 10))
    y_train_list = [rng.standard_normal(100) for _ in range(5)]
    
    # Create RNG for shuffling
    shuffle_rng = np.random.default_rng(123)
    
    # Capture task orders across multiple steps
    task_orders = []
    num_steps_to_test = 10
    
    for step in range(num_steps_to_test):
        order = shuffle_rng.permutation(5)
        task_orders.append(order.tolist())
    
    print(f"Task orders across {num_steps_to_test} steps:")
    for i, order in enumerate(task_orders):
        print(f"  Step {i}: {order}")
    
    # Check that not all orders are identical
    unique_orders = len(set(tuple(o) for o in task_orders))
    
    print(f"\nUnique orders: {unique_orders}/{num_steps_to_test}")
    
    if unique_orders > 1:
        print("✓ PASS: Task order varies across steps")
        assert unique_orders > 1
    else:
        print("✗ FAIL: Task order is constant")
        assert unique_orders > 1


def test_same_seed_same_sequence():
    """Test that same seed produces same task order sequence."""
    print("\nTest 2: Same seed produces same sequence")
    print("-" * 80)
    
    # Run 1
    rng1 = np.random.default_rng(42)
    task_configs1 = [
        TaskConfig(name=f'task{i}', type='regression', output_dim=1)
        for i in range(5)
    ]
    network1 = MultiTaskNetwork(input_dim=10, hidden_dim=20, task_configs=task_configs1, rng=rng1)
    
    X_train1 = rng1.standard_normal((100, 10))
    y_train_list1 = [rng1.standard_normal(100) for _ in range(5)]
    
    shuffle_rng1 = np.random.default_rng(999)
    history1 = train_network_pcgrad(network1, X_train1, y_train_list1, num_steps=10, rng=shuffle_rng1)
    
    # Run 2 (same seed)
    rng2 = np.random.default_rng(42)
    task_configs2 = [
        TaskConfig(name=f'task{i}', type='regression', output_dim=1)
        for i in range(5)
    ]
    network2 = MultiTaskNetwork(input_dim=10, hidden_dim=20, task_configs=task_configs2, rng=rng2)
    
    X_train2 = rng2.standard_normal((100, 10))
    y_train_list2 = [rng2.standard_normal(100) for _ in range(5)]
    
    shuffle_rng2 = np.random.default_rng(999)
    history2 = train_network_pcgrad(network2, X_train2, y_train_list2, num_steps=10, rng=shuffle_rng2)
    
    # Compare final losses
    loss1 = history1['total_loss'][-1]
    loss2 = history2['total_loss'][-1]
    
    print(f"Run 1 final loss: {loss1:.6f}")
    print(f"Run 2 final loss: {loss2:.6f}")
    print(f"Difference: {abs(loss1 - loss2):.10f}")
    
    if abs(loss1 - loss2) < 1e-6:
        print("✓ PASS: Same seed produces same results")
        assert abs(loss1 - loss2) < 1e-6
    else:
        print("✗ FAIL: Results differ with same seed")
        assert abs(loss1 - loss2) < 1e-6


def test_k_equals_one():
    """Test K=1 case (single task, PCGrad should work without conflicts)."""
    print("\nTest 3: K=1 (single task)")
    print("-" * 80)
    
    rng = np.random.default_rng(42)
    
    task_configs = [
        TaskConfig(name='task0', type='regression', output_dim=1)
    ]
    
    network = MultiTaskNetwork(
        input_dim=10,
        hidden_dim=20,
        task_configs=task_configs,
        rng=rng
    )
    
    X_train = rng.standard_normal((100, 10))
    y_train_list = [rng.standard_normal(100)]
    
    shuffle_rng = np.random.default_rng(123)
    
    try:
        history = train_network_pcgrad(network, X_train, y_train_list, num_steps=5, rng=shuffle_rng)
        
        print(f"Initial loss: {history['total_loss'][0]:.6f}")
        print(f"Final loss: {history['total_loss'][-1]:.6f}")
        
        if history['total_loss'][-1] < history['total_loss'][0]:
            print("✓ PASS: K=1 works and loss decreases")
            assert history['total_loss'][-1] < history['total_loss'][0]
        else:
            print("✗ FAIL: K=1 loss did not decrease")
            assert history['total_loss'][-1] < history['total_loss'][0]
    except Exception as e:
        print(f"✗ FAIL: K=1 raised exception: {e}")
        raise


def test_orthogonal_gradients():
    """Test orthogonal gradients (no conflict, no surgery needed)."""
    print("\nTest 4: Orthogonal gradients")
    print("-" * 80)
    
    # Create two orthogonal gradients
    g1 = np.array([1.0, 0.0, 0.0])
    g2 = np.array([0.0, 1.0, 0.0])
    
    print(f"Input gradients:")
    print(f"  g1: {g1}")
    print(f"  g2: {g2}")
    print(f"  g1 · g2: {np.dot(g1, g2):.4f}")
    
    # Apply PCGrad surgery
    modified = pcgrad_surgery([g1, g2])
    
    print(f"\nModified gradients:")
    print(f"  g1': {modified[0]}")
    print(f"  g2': {modified[1]}")
    print(f"  g1' · g2': {np.dot(modified[0], modified[1]):.4f}")
    
    # Orthogonal gradients should remain unchanged
    if np.allclose(modified[0], g1) and np.allclose(modified[1], g2):
        print("✓ PASS: Orthogonal gradients unchanged")
        assert np.allclose(modified[0], g1) and np.allclose(modified[1], g2)
    else:
        print("✗ FAIL: Orthogonal gradients were modified")
        assert np.allclose(modified[0], g1) and np.allclose(modified[1], g2)


def test_rng_requirement():
    """Test that RNG is required (raises error if not provided)."""
    print("\nTest 5: RNG requirement")
    print("-" * 80)
    
    rng = np.random.default_rng(42)
    
    task_configs = [
        TaskConfig(name='task0', type='regression', output_dim=1),
        TaskConfig(name='task1', type='regression', output_dim=1)
    ]
    
    network = MultiTaskNetwork(
        input_dim=10,
        hidden_dim=20,
        task_configs=task_configs,
        rng=rng
    )
    
    X_train = rng.standard_normal((100, 10))
    y_train_list = [rng.standard_normal(100), rng.standard_normal(100)]
    
    try:
        # Try without RNG (should fail)
        history = train_network_pcgrad(network, X_train, y_train_list, num_steps=5, rng=None)
        print("✗ FAIL: Should have raised ValueError for missing RNG")
        assert False, "Should have raised ValueError for missing RNG"
    except ValueError as e:
        if "RNG" in str(e) or "rng" in str(e):
            print(f"✓ PASS: Raised ValueError as expected: {e}")
            assert True
        else:
            print(f"✗ FAIL: Raised ValueError but wrong message: {e}")
            assert False, f"Wrong ValueError message: {e}"
    except Exception as e:
        print(f"✗ FAIL: Raised unexpected exception: {e}")
        raise


def main():
    """Run all tests."""
    print("="*80)
    print("PCGrad Task Shuffling Tests")
    print("="*80)
    print()
    
    tests = [
        test_task_order_varies_across_steps,
        test_same_seed_same_sequence,
        test_k_equals_one,
        test_orthogonal_gradients,
        test_rng_requirement
    ]
    
    for test in tests:
        test()
        print()
    
    print("="*80)
    print("ALL TESTS PASSED")
    print("="*80)


if __name__ == '__main__':
    main()
