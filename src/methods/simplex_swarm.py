"""
SimplexSwarm: Derivative-Free, Constraint-Preserving Task-Weight Search

Configuration:
- Population size N = 8
- Iterations T = 9
- Total evaluations = N * (T + 1) = 80
- Initial inertia = 0.9
- Final inertia = 0.4
- Cognitive coefficient c1 = 1.5
- Social coefficient c2 = 1.5
- Maximum velocity = 0.3
- Diversity threshold = 0.35
- Mutation scale = 0.08
"""

import numpy as np
from typing import Callable, Dict, List, Tuple
from dataclasses import dataclass
import sys
sys.path.append('..')
from src.utils.simplex_projection import project_floored_simplex, get_weight_floor, is_feasible


@dataclass
class SimplexSwarmConfig:
    """Configuration for SimplexSwarm algorithm."""
    population_size: int = 8
    num_iterations: int = 9
    inertia_max: float = 0.9
    inertia_min: float = 0.4
    c1: float = 1.5  # Cognitive coefficient
    c2: float = 1.5  # Social coefficient
    v_max: float = 0.3  # Maximum velocity
    diversity_threshold: float = 0.35
    mutation_scale: float = 0.08
    floor_fraction: float = 0.1
    
    @property
    def total_evaluations(self) -> int:
        """Total number of objective evaluations."""
        return self.population_size * (self.num_iterations + 1)


class SimplexSwarm:
    """
    SimplexSwarm optimizer for task weight search.
    
    Finds optimal task weights on the floored simplex:
        {w : Σw_k = 1, w_k ≥ ε for all k}
    where ε = 0.1 / K.
    """
    
    def __init__(
        self,
        num_tasks: int,
        objective_function: Callable[[np.ndarray], float],
        rng: np.random.Generator,
        config: SimplexSwarmConfig = None,
        # Ablation study flags (defaults preserve current behavior)
        use_inertia_decay: bool = True,
        use_mutation: bool = True,
        repair: str = 'exact',
        penalty_lambda: float = 1.0,
        diversity_check_interval: int = 1
    ):
        """
        Initialize SimplexSwarm.
        
        Args:
            num_tasks: Number of tasks K
            objective_function: Function to minimize f(w) -> float
            rng: Random number generator
            config: Algorithm configuration
            use_inertia_decay: If False, use constant inertia (w_max throughout)
            use_mutation: If False, skip diversity-based mutation
            repair: Constraint repair method {'exact', 'l1', 'penalty', 'softmax'}
            penalty_lambda: Penalty coefficient for repair='penalty'
            diversity_check_interval: Interval for diversity checks (1=every iteration, None=never)
        """
        self.K = num_tasks
        self.objective_function = objective_function
        self.rng = rng
        self.config = config or SimplexSwarmConfig()
        
        # Ablation flags
        self.use_inertia_decay = use_inertia_decay
        self.use_mutation = use_mutation
        self.repair = repair
        self.penalty_lambda = penalty_lambda
        self.diversity_check_interval = diversity_check_interval
        
        # Set objective based on repair method
        if repair == 'penalty':
            self.objective = self._objective_with_penalty
        else:
            self.objective = objective_function
        
        # Compute weight floor
        self.epsilon = get_weight_floor(self.K, self.config.floor_fraction)
        
        # Swarm state
        self.positions = None  # (N, K) - weights for exact/l1/penalty, logits for softmax
        self.velocities = None  # (N, K)
        self.personal_best_positions = None  # (N, K)
        self.personal_best_fitness = None  # (N,)
        self.global_best_position = None  # (K,)
        self.global_best_fitness = float('inf')
        
        # Tracking
        self.evaluation_count = 0
        self.mutation_count = 0
        self.feasible_count = 0
        self.total_candidates = 0
        self.history = {
            'iterations': [],
            'global_best_fitness': [],
            'mean_fitness': [],
            'diversity': [],
            'mutation_events': []
        }
        self.initial_diversity = None
    
    def _apply_repair(self, w):
        """Apply constraint repair based on self.repair flag."""
        self.total_candidates += 1
        
        if self.repair == 'exact':
            # Euclidean projection
            w_repaired = project_floored_simplex(w, self.epsilon)
            self.feasible_count += 1
            return w_repaired
        
        elif self.repair == 'l1':
            # Clip + L1 renormalization
            w_clipped = np.maximum(w, self.epsilon)
            w_repaired = w_clipped / w_clipped.sum()
            self.feasible_count += 1
            return w_repaired
        
        elif self.repair == 'penalty':
            # No repair, return raw
            return w
        
        elif self.repair == 'softmax':
            # Handled separately in logit space
            raise ValueError("Softmax repair should use _logits_to_weights")
        
        else:
            raise ValueError(f"Unknown repair method: {self.repair}")
    
    def _is_feasible(self, w, tol=1e-6):
        """Check if weights are feasible."""
        return np.all(w >= self.epsilon - tol) and abs(w.sum() - 1.0) < tol
    
    def _objective_with_penalty(self, w):
        """Objective function with penalty for infeasible weights (penalty repair only)."""
        self.total_candidates += 1
        
        if self._is_feasible(w):
            self.feasible_count += 1
            # Normalize to ensure sum=1 for evaluation
            w_norm = w / w.sum()
            return self.objective_function(w_norm)
        else:
            # Compute penalty
            violation = 0.0
            violation += np.sum(np.maximum(0, self.epsilon - w))
            violation += abs(w.sum() - 1.0)
            return self.penalty_lambda * violation
    
    # Softmax-specific methods
    def _logits_to_weights(self, z):
        """Convert logits to weights via softmax with floor."""
        w_raw = np.exp(z - z.max())  # Numerical stability
        w_norm = w_raw / w_raw.sum()
        return self.epsilon + (1 - self.K * self.epsilon) * w_norm
    
    def _weights_to_logits(self, w):
        """Convert weights to logits (inverse softmax)."""
        w_unscaled = (w - self.epsilon) / (1 - self.K * self.epsilon)
        w_unscaled = np.clip(w_unscaled, 1e-10, 1 - 1e-10)
        return np.log(w_unscaled)
    
    def initialize_population(self):
        """
        Initialize swarm population.
        
        - Particle 1: Uniform weights (1/K, 1/K, ..., 1/K)
        - Particles 2-N: Sample from Dirichlet(1), apply repair
        - Velocities: Zero
        """
        N = self.config.population_size
        
        if self.repair == 'softmax':
            # Initialize in logit space
            self.positions = np.zeros((N, self.K))  # logits
            self.velocities = np.zeros((N, self.K))
            
            # Particle 0: uniform
            w0 = np.ones(self.K) / self.K
            self.positions[0] = self._weights_to_logits(w0)
            
            # Particles 1..N-1: Dirichlet
            for i in range(1, N):
                w = self.rng.dirichlet(np.ones(self.K))
                w_floored = self.epsilon + (1 - self.K * self.epsilon) * w
                self.positions[i] = self._weights_to_logits(w_floored)
            
            self.personal_best_positions = self.positions.copy()
            self.personal_best_fitness = np.zeros(N)
            
            for i in range(N):
                w = self._logits_to_weights(self.positions[i])
                fitness = self.objective(w)
                self.personal_best_fitness[i] = fitness
                self.evaluation_count += 1
                self.total_candidates += 1
                self.feasible_count += 1
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.positions[i].copy()
        
        else:
            # Initialize in weight space
            self.positions = np.zeros((N, self.K))
            self.velocities = np.zeros((N, self.K))
            
            # Particle 1: Uniform weights
            self.positions[0] = np.ones(self.K) / self.K
            
            # Particles 2-N: Dirichlet(1) samples
            for i in range(1, N):
                w = self.rng.dirichlet(np.ones(self.K))
                if self.repair == 'penalty':
                    self.positions[i] = w  # Raw initialization
                else:
                    self.positions[i] = self._apply_repair(w)
            
            # Evaluate initial population
            self.personal_best_positions = self.positions.copy()
            self.personal_best_fitness = np.zeros(N)
            
            for i in range(N):
                fitness = self.objective(self.positions[i])
                self.personal_best_fitness[i] = fitness
                self.evaluation_count += 1
                
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.positions[i].copy()
        
        # Compute initial diversity
        self.initial_diversity = self.compute_diversity()
        
        # Record initial state
        self.history['iterations'].append(0)
        self.history['global_best_fitness'].append(self.global_best_fitness)
        self.history['mean_fitness'].append(np.mean(self.personal_best_fitness))
        self.history['diversity'].append(self.initial_diversity)
        self.history['mutation_events'].append(False)
    
    def compute_diversity(self) -> float:
        """
        Compute population diversity.
        
        D = (1/N) * Σ ||x_i - mean(x)||_2
        """
        mean_position = np.mean(self.positions, axis=0)
        distances = np.linalg.norm(self.positions - mean_position, axis=1)
        return np.mean(distances)
    
    def compute_inertia(self, iteration: int) -> float:
        """
        Compute inertia weight.
        
        If use_inertia_decay=True: linearly decreasing
        If use_inertia_decay=False: constant (w_max)
        
        w_t = w_max - (w_max - w_min) * t / T
        """
        if not self.use_inertia_decay:
            return self.config.inertia_max
        
        T = self.config.num_iterations
        w_max = self.config.inertia_max
        w_min = self.config.inertia_min
        
        return w_max - (w_max - w_min) * iteration / T
    
    def update_velocity_and_position(self, iteration: int):
        """
        Update particle velocities and positions.
        
        v_i = clip(w * v_i + c1*r1*(p_i - x_i) + c2*r2*(g - x_i), -v_max, v_max)
        x_i = repair(x_i + v_i)
        """
        N = self.config.population_size
        inertia = self.compute_inertia(iteration)
        
        if self.repair == 'softmax':
            # PSO in logit space
            for i in range(N):
                # Random coefficients
                r1 = self.rng.random(self.K)
                r2 = self.rng.random(self.K)
                
                # Velocity update
                cognitive = self.config.c1 * r1 * (self.personal_best_positions[i] - self.positions[i])
                social = self.config.c2 * r2 * (self.global_best_position - self.positions[i])
                
                self.velocities[i] = inertia * self.velocities[i] + cognitive + social
                
                # Clip velocity
                self.velocities[i] = np.clip(
                    self.velocities[i],
                    -self.config.v_max,
                    self.config.v_max
                )
                
                # Position update (no projection needed in logit space)
                self.positions[i] = self.positions[i] + self.velocities[i]
                self.total_candidates += 1
                self.feasible_count += 1
        
        else:
            # PSO in weight space
            for i in range(N):
                # Random coefficients
                r1 = self.rng.random(self.K)
                r2 = self.rng.random(self.K)
                
                # Velocity update
                cognitive = self.config.c1 * r1 * (self.personal_best_positions[i] - self.positions[i])
                social = self.config.c2 * r2 * (self.global_best_position - self.positions[i])
                
                self.velocities[i] = inertia * self.velocities[i] + cognitive + social
                
                # Clip velocity
                self.velocities[i] = np.clip(
                    self.velocities[i],
                    -self.config.v_max,
                    self.config.v_max
                )
                
                # Position update with repair
                new_position = self.positions[i] + self.velocities[i]
                if self.repair == 'penalty':
                    self.positions[i] = new_position  # Raw, no repair
                else:
                    self.positions[i] = self._apply_repair(new_position)
    
    def evaluate_population(self):
        """Evaluate fitness for all particles and update bests."""
        N = self.config.population_size
        
        if self.repair == 'softmax':
            # Evaluate in weight space
            for i in range(N):
                w = self._logits_to_weights(self.positions[i])
                fitness = self.objective(w)
                self.evaluation_count += 1
                
                # Update personal best
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_positions[i] = self.positions[i].copy()
                
                # Update global best
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.positions[i].copy()
        
        else:
            for i in range(N):
                fitness = self.objective(self.positions[i])
                self.evaluation_count += 1
                
                # Update personal best
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_positions[i] = self.positions[i].copy()
                
                # Update global best
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.positions[i].copy()
    
    def check_and_apply_mutation(self, iteration: int) -> bool:
        """
        Check diversity and apply mutation if needed.
        
        If use_mutation=False, skip mutation entirely.
        If diversity_check_interval is None, never check.
        If iteration % diversity_check_interval != 0, skip this iteration.
        
        If D_t < threshold * D_0:
            Reinitialize floor(N/2) worst particles
            New position: x_i = repair(g + mutation_scale * N(0, I))
            Reset velocities to zero
        
        Returns:
            True if mutation was applied
        """
        if not self.use_mutation:
            return False
        
        # Check if we should perform diversity check this iteration
        if self.diversity_check_interval is None:
            return False
        
        if iteration % self.diversity_check_interval != 0:
            return False
        
        current_diversity = self.compute_diversity()
        threshold = self.config.diversity_threshold * self.initial_diversity
        
        if current_diversity < threshold:
            self.mutation_count += 1
            N = self.config.population_size
            num_to_mutate = N // 2
            
            # Find worst particles
            worst_indices = np.argsort(self.personal_best_fitness)[-num_to_mutate:]
            
            # Mutate worst particles
            if self.repair == 'softmax':
                for i in worst_indices:
                    noise = self.rng.normal(0, 1, self.K)
                    self.positions[i] = self.global_best_position + self.config.mutation_scale * noise
                    self.velocities[i] = np.zeros(self.K)
                    self.total_candidates += 1
                    self.feasible_count += 1
            else:
                for i in worst_indices:
                    noise = self.rng.normal(0, 1, self.K)
                    new_position = self.global_best_position + self.config.mutation_scale * noise
                    if self.repair == 'penalty':
                        self.positions[i] = new_position
                    else:
                        self.positions[i] = self._apply_repair(new_position)
                    self.velocities[i] = np.zeros(self.K)
            
            return True
        
        return False
    
    def optimize(self) -> Tuple[np.ndarray, float, Dict]:
        """
        Run SimplexSwarm optimization.
        
        Returns:
            best_weights: Best task weights found
            best_fitness: Best fitness value
            history: Optimization history
        """
        # Initialize
        self.initialize_population()
        
        # Main loop
        for t in range(1, self.config.num_iterations + 1):
            # Update velocities and positions
            self.update_velocity_and_position(t)
            
            # Evaluate
            self.evaluate_population()
            
            # Check diversity and mutate if needed
            mutation_applied = self.check_and_apply_mutation(t)
            
            # Record history
            diversity = self.compute_diversity()
            self.history['iterations'].append(t)
            self.history['global_best_fitness'].append(self.global_best_fitness)
            self.history['mean_fitness'].append(np.mean(self.personal_best_fitness))
            self.history['diversity'].append(diversity)
            self.history['mutation_events'].append(mutation_applied)
        
        # Verify evaluation count
        expected_evals = self.config.total_evaluations
        assert self.evaluation_count == expected_evals, \
            f"Evaluation count mismatch: {self.evaluation_count} != {expected_evals}"
        
        # Return final weights based on repair method
        if self.repair == 'softmax':
            final_weights = self._logits_to_weights(self.global_best_position)
        elif self.repair == 'penalty':
            # Project final weights for penalty method
            final_weights = self.global_best_position
            if not self._is_feasible(final_weights):
                final_weights = project_floored_simplex(final_weights, self.epsilon)
        else:
            final_weights = self.global_best_position
        
        return final_weights, self.global_best_fitness, self.history


def run_simplexswarm(
    num_tasks: int,
    objective_function: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    config: SimplexSwarmConfig = None
) -> Tuple[np.ndarray, float, Dict]:
    """
    Convenience function to run SimplexSwarm.
    
    Args:
        num_tasks: Number of tasks K
        objective_function: Function to minimize f(w) -> float
        rng: Random number generator
        config: Algorithm configuration (optional)
        
    Returns:
        best_weights: Best task weights found
        best_fitness: Best fitness value
        history: Optimization history
    """
    swarm = SimplexSwarm(num_tasks, objective_function, rng, config)
    return swarm.optimize()


if __name__ == "__main__":
    # Quick test
    print("Testing SimplexSwarm...")
    
    # Simple quadratic objective
    def test_objective(w):
        """Minimize distance from [0.5, 0.3, 0.2]"""
        target = np.array([0.5, 0.3, 0.2])
        return np.sum((w - target) ** 2)
    
    rng = np.random.default_rng(42)
    K = 3
    
    best_w, best_f, history = run_simplexswarm(K, test_objective, rng)
    
    print(f"Best weights: {best_w}")
    print(f"Best fitness: {best_f:.6f}")
    print(f"Sum: {best_w.sum():.10f}")
    print(f"Min weight: {best_w.min():.10f}")
    print(f"Floor (epsilon): {0.1/K:.10f}")
    print(f"Evaluations: {len(history['iterations']) * 8}")
    print(f"Feasible: {is_feasible(best_w, 0.1/K)}")
    
    print("\nSimplexSwarm test passed!")
