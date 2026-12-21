#!/usr/bin/env python3
"""
Phase 3a: Full ablation study on four benchmarks.

Variants:
- Full: Exact Euclidean projection (baseline)
- V1: No decay (constant inertia)
- V2a: Clip + L1 renormalization
- V2b: Raw candidates + penalty fitness
- V2c: Softmax parametrization
- V3: No mutation (no diversity recovery)

Benchmarks: digits6, synth5, synth10, synth20
Seeds: 0-29 (30 seeds per variant per benchmark)
Total: 6 variants × 4 benchmarks × 30 seeds = 720 experiments
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys
sys.path.append('.')
import json
import time
import numpy as np
from pathlib import Path
from multiprocessing import Pool

from src.experiments.runner import load_benchmark, train_single_task_references, create_objective_function
from src.models.multitask_network import MultiTaskNetwork, train_network
from src.evaluation.metrics import evaluate_network, compute_multitask_gain, compute_baseline_variances
from src.utils.seeds import SeedManager
from src.methods.simplex_swarm import (
    run_simplexswarm, SimplexSwarmConfig, 
    project_floored_simplex, get_weight_floor
)


# ============================================================================
# Variant Implementations
# ============================================================================

class SimplexSwarmV1:
    """V1: Constant inertia (no decay)."""
    def __init__(self, num_tasks, objective_function, rng, config=None):
        self.K = num_tasks
        self.objective = objective_function
        self.rng = rng
        self.config = config or SimplexSwarmConfig()
        self.epsilon = get_weight_floor(self.K, self.config.floor_fraction)
        self.positions = None
        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_fitness = None
        self.global_best_position = None
        self.global_best_fitness = float('inf')
        self.evaluation_count = 0
        self.mutation_count = 0
        self.initial_diversity = None
        self.feasible_count = 0
        self.total_candidates = 0
    
    def initialize_population(self):
        N = self.config.population_size
        self.positions = np.zeros((N, self.K))
        self.velocities = np.zeros((N, self.K))
        self.positions[0] = np.ones(self.K) / self.K
        for i in range(1, N):
            w = self.rng.dirichlet(np.ones(self.K))
            self.positions[i] = project_floored_simplex(w, self.epsilon)
        self.personal_best_positions = self.positions.copy()
        self.personal_best_fitness = np.zeros(N)
        for i in range(N):
            fitness = self.objective(self.positions[i])
            self.personal_best_fitness[i] = fitness
            self.evaluation_count += 1
            if fitness < self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_position = self.positions[i].copy()
        self.initial_diversity = self.compute_diversity()
    
    def compute_diversity(self):
        mean_position = np.mean(self.positions, axis=0)
        return np.mean(np.linalg.norm(self.positions - mean_position, axis=1))
    
    def optimize(self):
        self.initialize_population()
        inertia = self.config.inertia_max  # ABLATION: constant (no decay)
        for t in range(1, self.config.num_iterations + 1):
            N = self.config.population_size
            for i in range(N):
                r1 = self.rng.random(self.K)
                r2 = self.rng.random(self.K)
                cognitive = self.config.c1 * r1 * (self.personal_best_positions[i] - self.positions[i])
                social = self.config.c2 * r2 * (self.global_best_position - self.positions[i])
                self.velocities[i] = inertia * self.velocities[i] + cognitive + social
                self.velocities[i] = np.clip(self.velocities[i], -self.config.v_max, self.config.v_max)
                new_position = self.positions[i] + self.velocities[i]
                self.positions[i] = project_floored_simplex(new_position, self.epsilon)
                self.total_candidates += 1
                self.feasible_count += 1
            for i in range(N):
                fitness = self.objective(self.positions[i])
                self.evaluation_count += 1
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_positions[i] = self.positions[i].copy()
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.positions[i].copy()
            current_diversity = self.compute_diversity()
            if current_diversity < self.config.diversity_threshold * self.initial_diversity:
                self.mutation_count += 1
                num_to_mutate = N // 2
                worst_indices = np.argsort(self.personal_best_fitness)[-num_to_mutate:]
                for i in worst_indices:
                    noise = self.rng.normal(0, 1, self.K)
                    new_position = self.global_best_position + self.config.mutation_scale * noise
                    self.positions[i] = project_floored_simplex(new_position, self.epsilon)
                    self.velocities[i] = np.zeros(self.K)
                    self.total_candidates += 1
                    self.feasible_count += 1
        return self.global_best_position, self.global_best_fitness


class SimplexSwarmV2a:
    """V2a: Clip + L1 renormalization (no Euclidean projection)."""
    def __init__(self, num_tasks, objective_function, rng, config=None):
        self.K = num_tasks
        self.objective = objective_function
        self.rng = rng
        self.config = config or SimplexSwarmConfig()
        self.epsilon = get_weight_floor(self.K, self.config.floor_fraction)
        self.positions = None
        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_fitness = None
        self.global_best_position = None
        self.global_best_fitness = float('inf')
        self.evaluation_count = 0
        self.mutation_count = 0
        self.initial_diversity = None
        self.feasible_count = 0
        self.total_candidates = 0
    
    def _renormalize(self, w):
        """Clip + L1 renormalization instead of Euclidean projection."""
        w_clipped = np.maximum(w, self.epsilon)
        return w_clipped / w_clipped.sum()
    
    def initialize_population(self):
        N = self.config.population_size
        self.positions = np.zeros((N, self.K))
        self.velocities = np.zeros((N, self.K))
        self.positions[0] = np.ones(self.K) / self.K
        for i in range(1, N):
            w = self.rng.dirichlet(np.ones(self.K))
            self.positions[i] = self._renormalize(w)
        self.personal_best_positions = self.positions.copy()
        self.personal_best_fitness = np.zeros(N)
        for i in range(N):
            fitness = self.objective(self.positions[i])
            self.personal_best_fitness[i] = fitness
            self.evaluation_count += 1
            if fitness < self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_position = self.positions[i].copy()
        self.initial_diversity = self.compute_diversity()
    
    def compute_diversity(self):
        mean_position = np.mean(self.positions, axis=0)
        return np.mean(np.linalg.norm(self.positions - mean_position, axis=1))
    
    def optimize(self):
        self.initialize_population()
        for t in range(1, self.config.num_iterations + 1):
            N = self.config.population_size
            inertia = self.config.inertia_max - (self.config.inertia_max - self.config.inertia_min) * (t / self.config.num_iterations)
            for i in range(N):
                r1 = self.rng.random(self.K)
                r2 = self.rng.random(self.K)
                cognitive = self.config.c1 * r1 * (self.personal_best_positions[i] - self.positions[i])
                social = self.config.c2 * r2 * (self.global_best_position - self.positions[i])
                self.velocities[i] = inertia * self.velocities[i] + cognitive + social
                self.velocities[i] = np.clip(self.velocities[i], -self.config.v_max, self.config.v_max)
                new_position = self.positions[i] + self.velocities[i]
                self.positions[i] = self._renormalize(new_position)  # ABLATION: renormalize
                self.total_candidates += 1
                self.feasible_count += 1
            for i in range(N):
                fitness = self.objective(self.positions[i])
                self.evaluation_count += 1
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_positions[i] = self.positions[i].copy()
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.positions[i].copy()
            current_diversity = self.compute_diversity()
            if current_diversity < self.config.diversity_threshold * self.initial_diversity:
                self.mutation_count += 1
                num_to_mutate = N // 2
                worst_indices = np.argsort(self.personal_best_fitness)[-num_to_mutate:]
                for i in worst_indices:
                    noise = self.rng.normal(0, 1, self.K)
                    new_position = self.global_best_position + self.config.mutation_scale * noise
                    self.positions[i] = self._renormalize(new_position)
                    self.velocities[i] = np.zeros(self.K)
                    self.total_candidates += 1
                    self.feasible_count += 1
        return self.global_best_position, self.global_best_fitness


class SimplexSwarmV2b:
    """V2b: Raw candidates + penalty fitness (no projection)."""
    def __init__(self, num_tasks, objective_function, rng, config=None):
        self.K = num_tasks
        self.base_objective = objective_function
        self.rng = rng
        self.config = config or SimplexSwarmConfig()
        self.epsilon = get_weight_floor(self.K, self.config.floor_fraction)
        self.penalty_coef = 1000.0  # Penalty coefficient
        self.positions = None
        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_fitness = None
        self.global_best_position = None
        self.global_best_fitness = float('inf')
        self.evaluation_count = 0
        self.mutation_count = 0
        self.initial_diversity = None
        self.feasible_count = 0
        self.total_candidates = 0
    
    def _is_feasible(self, w):
        """Check if weights are feasible."""
        return np.all(w >= self.epsilon) and np.abs(w.sum() - 1.0) < 1e-6
    
    def _penalized_objective(self, w):
        """Objective with penalty for infeasibility."""
        violation = 0.0
        # Penalty for negative weights
        violation += np.sum(np.maximum(0, self.epsilon - w))
        # Penalty for sum != 1
        violation += abs(w.sum() - 1.0)
        
        self.total_candidates += 1
        if self._is_feasible(w):
            self.feasible_count += 1
            return self.base_objective(w / w.sum())  # Normalize for evaluation
        else:
            # Return penalty (don't call base_objective for infeasible)
            return self.penalty_coef * violation
    
    def initialize_population(self):
        N = self.config.population_size
        self.positions = np.zeros((N, self.K))
        self.velocities = np.zeros((N, self.K))
        self.positions[0] = np.ones(self.K) / self.K
        for i in range(1, N):
            w = self.rng.dirichlet(np.ones(self.K))
            self.positions[i] = w  # Raw initialization
        self.personal_best_positions = self.positions.copy()
        self.personal_best_fitness = np.zeros(N)
        for i in range(N):
            fitness = self._penalized_objective(self.positions[i])
            self.personal_best_fitness[i] = fitness
            self.evaluation_count += 1
            if fitness < self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_position = self.positions[i].copy()
        self.initial_diversity = self.compute_diversity()
    
    def compute_diversity(self):
        mean_position = np.mean(self.positions, axis=0)
        return np.mean(np.linalg.norm(self.positions - mean_position, axis=1))
    
    def optimize(self):
        self.initialize_population()
        for t in range(1, self.config.num_iterations + 1):
            N = self.config.population_size
            inertia = self.config.inertia_max - (self.config.inertia_max - self.config.inertia_min) * (t / self.config.num_iterations)
            for i in range(N):
                r1 = self.rng.random(self.K)
                r2 = self.rng.random(self.K)
                cognitive = self.config.c1 * r1 * (self.personal_best_positions[i] - self.positions[i])
                social = self.config.c2 * r2 * (self.global_best_position - self.positions[i])
                self.velocities[i] = inertia * self.velocities[i] + cognitive + social
                self.velocities[i] = np.clip(self.velocities[i], -self.config.v_max, self.config.v_max)
                self.positions[i] = self.positions[i] + self.velocities[i]  # ABLATION: raw (no projection)
            for i in range(N):
                fitness = self._penalized_objective(self.positions[i])
                self.evaluation_count += 1
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_positions[i] = self.positions[i].copy()
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.positions[i].copy()
            current_diversity = self.compute_diversity()
            if current_diversity < self.config.diversity_threshold * self.initial_diversity:
                self.mutation_count += 1
                num_to_mutate = N // 2
                worst_indices = np.argsort(self.personal_best_fitness)[-num_to_mutate:]
                for i in worst_indices:
                    noise = self.rng.normal(0, 1, self.K)
                    self.positions[i] = self.global_best_position + self.config.mutation_scale * noise  # Raw
                    self.velocities[i] = np.zeros(self.K)
        
        # Return feasible version for final evaluation
        final_w = self.global_best_position
        if not self._is_feasible(final_w):
            final_w = project_floored_simplex(final_w, self.epsilon)
        return final_w, self.global_best_fitness


class SimplexSwarmV2c:
    """V2c: Softmax parametrization (PSO in logit space)."""
    def __init__(self, num_tasks, objective_function, rng, config=None):
        self.K = num_tasks
        self.objective = objective_function
        self.rng = rng
        self.config = config or SimplexSwarmConfig()
        self.epsilon = get_weight_floor(self.K, self.config.floor_fraction)
        self.logit_positions = None  # PSO operates in logit space
        self.velocities = None
        self.personal_best_logits = None
        self.personal_best_fitness = None
        self.global_best_logits = None
        self.global_best_fitness = float('inf')
        self.evaluation_count = 0
        self.mutation_count = 0
        self.initial_diversity = None
        self.feasible_count = 0
        self.total_candidates = 0
    
    def _logits_to_weights(self, z):
        """Convert logits to weights via softmax with epsilon floor."""
        w_raw = np.exp(z - z.max())  # Numerical stability
        w_norm = w_raw / w_raw.sum()
        return self.epsilon + (1 - self.K * self.epsilon) * w_norm
    
    def _weights_to_logits(self, w):
        """Convert weights to logits (inverse softmax)."""
        # Remove floor
        w_unscaled = (w - self.epsilon) / (1 - self.K * self.epsilon)
        w_unscaled = np.clip(w_unscaled, 1e-10, 1 - 1e-10)
        return np.log(w_unscaled)
    
    def initialize_population(self):
        N = self.config.population_size
        self.logit_positions = np.zeros((N, self.K))
        self.velocities = np.zeros((N, self.K))
        
        # Initialize with uniform weights
        w0 = np.ones(self.K) / self.K
        self.logit_positions[0] = self._weights_to_logits(w0)
        
        for i in range(1, N):
            w = self.rng.dirichlet(np.ones(self.K))
            w_floored = self.epsilon + (1 - self.K * self.epsilon) * w
            self.logit_positions[i] = self._weights_to_logits(w_floored)
        
        self.personal_best_logits = self.logit_positions.copy()
        self.personal_best_fitness = np.zeros(N)
        
        for i in range(N):
            w = self._logits_to_weights(self.logit_positions[i])
            fitness = self.objective(w)
            self.personal_best_fitness[i] = fitness
            self.evaluation_count += 1
            self.total_candidates += 1
            self.feasible_count += 1
            if fitness < self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_logits = self.logit_positions[i].copy()
        
        self.initial_diversity = self.compute_diversity()
    
    def compute_diversity(self):
        mean_position = np.mean(self.logit_positions, axis=0)
        return np.mean(np.linalg.norm(self.logit_positions - mean_position, axis=1))
    
    def optimize(self):
        self.initialize_population()
        for t in range(1, self.config.num_iterations + 1):
            N = self.config.population_size
            inertia = self.config.inertia_max - (self.config.inertia_max - self.config.inertia_min) * (t / self.config.num_iterations)
            
            for i in range(N):
                r1 = self.rng.random(self.K)
                r2 = self.rng.random(self.K)
                cognitive = self.config.c1 * r1 * (self.personal_best_logits[i] - self.logit_positions[i])
                social = self.config.c2 * r2 * (self.global_best_logits - self.logit_positions[i])
                self.velocities[i] = inertia * self.velocities[i] + cognitive + social
                self.velocities[i] = np.clip(self.velocities[i], -self.config.v_max, self.config.v_max)
                self.logit_positions[i] = self.logit_positions[i] + self.velocities[i]
                self.total_candidates += 1
                self.feasible_count += 1
            
            for i in range(N):
                w = self._logits_to_weights(self.logit_positions[i])
                fitness = self.objective(w)
                self.evaluation_count += 1
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_logits[i] = self.logit_positions[i].copy()
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_logits = self.logit_positions[i].copy()
            
            current_diversity = self.compute_diversity()
            if current_diversity < self.config.diversity_threshold * self.initial_diversity:
                self.mutation_count += 1
                num_to_mutate = N // 2
                worst_indices = np.argsort(self.personal_best_fitness)[-num_to_mutate:]
                for i in worst_indices:
                    noise = self.rng.normal(0, 1, self.K)
                    self.logit_positions[i] = self.global_best_logits + self.config.mutation_scale * noise
                    self.velocities[i] = np.zeros(self.K)
                    self.total_candidates += 1
                    self.feasible_count += 1
        
        # Return weights
        final_weights = self._logits_to_weights(self.global_best_logits)
        return final_weights, self.global_best_fitness


class SimplexSwarmV3:
    """V3: No mutation (no diversity recovery)."""
    def __init__(self, num_tasks, objective_function, rng, config=None):
        self.K = num_tasks
        self.objective = objective_function
        self.rng = rng
        self.config = config or SimplexSwarmConfig()
        self.epsilon = get_weight_floor(self.K, self.config.floor_fraction)
        self.positions = None
        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_fitness = None
        self.global_best_position = None
        self.global_best_fitness = float('inf')
        self.evaluation_count = 0
        self.mutation_count = 0
        self.initial_diversity = None
        self.feasible_count = 0
        self.total_candidates = 0
    
    def initialize_population(self):
        N = self.config.population_size
        self.positions = np.zeros((N, self.K))
        self.velocities = np.zeros((N, self.K))
        self.positions[0] = np.ones(self.K) / self.K
        for i in range(1, N):
            w = self.rng.dirichlet(np.ones(self.K))
            self.positions[i] = project_floored_simplex(w, self.epsilon)
        self.personal_best_positions = self.positions.copy()
        self.personal_best_fitness = np.zeros(N)
        for i in range(N):
            fitness = self.objective(self.positions[i])
            self.personal_best_fitness[i] = fitness
            self.evaluation_count += 1
            if fitness < self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_position = self.positions[i].copy()
        self.initial_diversity = self.compute_diversity()
    
    def compute_diversity(self):
        mean_position = np.mean(self.positions, axis=0)
        return np.mean(np.linalg.norm(self.positions - mean_position, axis=1))
    
    def optimize(self):
        self.initialize_population()
        for t in range(1, self.config.num_iterations + 1):
            N = self.config.population_size
            inertia = self.config.inertia_max - (self.config.inertia_max - self.config.inertia_min) * (t / self.config.num_iterations)
            for i in range(N):
                r1 = self.rng.random(self.K)
                r2 = self.rng.random(self.K)
                cognitive = self.config.c1 * r1 * (self.personal_best_positions[i] - self.positions[i])
                social = self.config.c2 * r2 * (self.global_best_position - self.positions[i])
                self.velocities[i] = inertia * self.velocities[i] + cognitive + social
                self.velocities[i] = np.clip(self.velocities[i], -self.config.v_max, self.config.v_max)
                new_position = self.positions[i] + self.velocities[i]
                self.positions[i] = project_floored_simplex(new_position, self.epsilon)
                self.total_candidates += 1
                self.feasible_count += 1
            for i in range(N):
                fitness = self.objective(self.positions[i])
                self.evaluation_count += 1
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_positions[i] = self.positions[i].copy()
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.positions[i].copy()
            # ABLATION: skip mutation entirely
        return self.global_best_position, self.global_best_fitness


# ============================================================================
# Experiment Runner
# ============================================================================

def run_full_variant(benchmark, seed):
    """Full variant: exact SimplexSwarm (baseline)."""
    data = load_benchmark(benchmark, seed)
    seed_manager = SeedManager(seed)
    single_task_metrics = train_single_task_references(data, seed_manager)
    objective = create_objective_function(data, seed_manager)
    
    rng = seed_manager.get_rng('simplexswarm')
    weights, _, history = run_simplexswarm(data['num_tasks'], objective, rng)
    
    rng_final = seed_manager.get_rng('final_model')
    network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng_final)
    train_network(network, data['X_train'], data['y_train_list'], weights, num_steps=50, lr=0.02)
    
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    val_metrics = evaluate_network(network, data['X_val'], data['y_val_list'], baseline_variances)
    test_metrics = evaluate_network(network, data['X_test'], data['y_test_list'], baseline_variances)
    delta_m = compute_multitask_gain(test_metrics, single_task_metrics)
    
    # Count feasible candidates (all are feasible with Euclidean projection)
    config = SimplexSwarmConfig()
    N = config.population_size
    T = config.num_iterations
    total_candidates = N * (T + 1)  # Init + T iterations
    feasible_count = total_candidates
    
    return {
        'benchmark': benchmark,
        'seed': seed,
        'variant': 'Full',
        'test_delta_m': float(delta_m),
        'final_validation_fitness': float(np.mean(val_metrics)),
        'final_weights': weights.tolist(),
        'mutation_count': 0,  # Not tracked in original
        'feasible_count': feasible_count,
        'total_candidates': total_candidates,
        'feasibility_rate': 1.0
    }


def run_variant_experiment(benchmark, seed, variant):
    """Run variant experiment."""
    data = load_benchmark(benchmark, seed)
    seed_manager = SeedManager(seed)
    single_task_metrics = train_single_task_references(data, seed_manager)
    objective = create_objective_function(data, seed_manager)
    
    K = data['num_tasks']
    rng = seed_manager.get_rng(f'ablation_{variant}')
    config = SimplexSwarmConfig()
    
    # Select variant
    if variant == 'V1':
        optimizer = SimplexSwarmV1(K, objective, rng, config)
    elif variant == 'V2a':
        optimizer = SimplexSwarmV2a(K, objective, rng, config)
    elif variant == 'V2b':
        optimizer = SimplexSwarmV2b(K, objective, rng, config)
    elif variant == 'V2c':
        optimizer = SimplexSwarmV2c(K, objective, rng, config)
    elif variant == 'V3':
        optimizer = SimplexSwarmV3(K, objective, rng, config)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    
    weights, best_fitness = optimizer.optimize()
    
    # Train final model
    rng_final = seed_manager.get_rng('final_model')
    network = MultiTaskNetwork(data['input_dim'], 24, data['task_configs'], rng_final)
    train_network(network, data['X_train'], data['y_train_list'], weights, num_steps=50, lr=0.02)
    
    # Evaluate
    baseline_variances = compute_baseline_variances(data['y_train_list'], data['task_configs'])
    val_metrics = evaluate_network(network, data['X_val'], data['y_val_list'], baseline_variances)
    test_metrics = evaluate_network(network, data['X_test'], data['y_test_list'], baseline_variances)
    delta_m = compute_multitask_gain(test_metrics, single_task_metrics)
    
    return {
        'benchmark': benchmark,
        'seed': seed,
        'variant': variant,
        'test_delta_m': float(delta_m),
        'final_validation_fitness': float(np.mean(val_metrics)),
        'final_weights': weights.tolist(),
        'mutation_count': optimizer.mutation_count,
        'feasible_count': optimizer.feasible_count,
        'total_candidates': optimizer.total_candidates,
        'feasibility_rate': float(optimizer.feasible_count / optimizer.total_candidates) if optimizer.total_candidates > 0 else 1.0
    }


def run_single_task(args):
    """Run single experiment."""
    benchmark, seed, variant = args
    
    # Check if exists
    result_file = Path(f'results/raw_logs/ablation/{benchmark}_seed{seed:02d}_{variant}.json')
    if result_file.exists():
        return None
    
    try:
        if variant == 'Full':
            result = run_full_variant(benchmark, seed)
        else:
            result = run_variant_experiment(benchmark, seed, variant)
        
        # Save
        result_file.parent.mkdir(parents=True, exist_ok=True)
        temp_file = result_file.with_suffix('.tmp')
        with open(temp_file, 'w') as f:
            json.dump(result, f, indent=2)
        temp_file.rename(result_file)
        
        print(f"✓ {benchmark:8s} seed{seed:02d} {variant:4s} | Δm={result['test_delta_m']:7.2f}% | feas={result['feasibility_rate']:.3f}")
        return result
        
    except Exception as e:
        print(f"✗ {benchmark:8s} seed{seed:02d} {variant:4s} | Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Run Phase 3a."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8, help='Number of parallel workers')
    args = parser.parse_args()
    
    benchmarks = ['digits6', 'synth5', 'synth10', 'synth20']
    variants = ['Full', 'V1', 'V2a', 'V2b', 'V2c', 'V3']
    seeds = list(range(30))
    
    tasks = [
        (benchmark, seed, variant)
        for benchmark in benchmarks
        for seed in seeds
        for variant in variants
    ]
    
    print("Phase 3a: Four-Benchmark Ablation Study")
    print(f"Benchmarks: {', '.join(benchmarks)}")
    print(f"Variants: {', '.join(variants)}")
    print(f"Seeds: 0-29 (30 per variant)")
    print(f"Total tasks: {len(tasks)} experiments")
    print(f"Workers: {args.workers}")
    print()
    
    start_time = time.time()
    
    if args.workers > 1:
        with Pool(processes=args.workers) as pool:
            results = pool.map(run_single_task, tasks)
    else:
        results = [run_single_task(task) for task in tasks]
    
    successes = sum(1 for r in results if r is not None)
    elapsed = time.time() - start_time
    
    print()
    print(f"Completed {successes}/{len(tasks)} experiments in {elapsed:.1f}s ({elapsed/60:.1f} minutes)")
    print()
    print("✓ Phase 3a complete! Results in results/raw_logs/ablation/")


if __name__ == '__main__':
    main()
