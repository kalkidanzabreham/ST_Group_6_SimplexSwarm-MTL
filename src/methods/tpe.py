"""TPE (Tree-structured Parzen Estimator) search."""
import numpy as np
from typing import Callable, Tuple, Dict, List
import sys
sys.path.append('..')
from src.utils.simplex_projection import project_floored_simplex, get_weight_floor


class TPEOptimizer:
    """Simple TPE implementation for simplex search."""
    
    def __init__(
        self,
        num_tasks: int,
        objective_function: Callable[[np.ndarray], float],
        rng: np.random.Generator,
        num_evaluations: int = 80,
        num_startup: int = 10,
        gamma: float = 0.25,
        num_candidates: int = 24
    ):
        self.K = num_tasks
        self.objective = objective_function
        self.rng = rng
        self.num_evaluations = num_evaluations
        self.num_startup = num_startup
        self.gamma = gamma
        self.num_candidates = num_candidates
        self.epsilon = get_weight_floor(num_tasks)
        
        self.history = {
            'evaluations': [],
            'fitness': [],
            'weights': []
        }
    
    def sample_random(self) -> np.ndarray:
        """Sample random weight from Dirichlet, project to floored simplex."""
        w = self.rng.dirichlet(np.ones(self.K))
        return project_floored_simplex(w, self.epsilon)
    
    def build_models(self, observations: List[Tuple[np.ndarray, float]]):
        """
        Build l(x) and g(x) models.
        
        Simple approach: use kernel density on good/bad splits.
        For simplex, we store the weight vectors directly.
        """
        # Sort by fitness
        sorted_obs = sorted(observations, key=lambda x: x[1])
        
        # Split into good and bad
        split_idx = max(1, int(self.gamma * len(sorted_obs)))
        
        self.good_weights = [w for w, _ in sorted_obs[:split_idx]]
        self.bad_weights = [w for w, _ in sorted_obs[split_idx:]]
    
    def sample_from_model(self, weights: List[np.ndarray], n: int) -> List[np.ndarray]:
        """Sample by adding Gaussian noise to existing weights."""
        samples = []
        for _ in range(n):
            # Pick random weight from set
            base = self.good_weights[self.rng.integers(0, len(self.good_weights))]
            # Add small noise and project
            noise = self.rng.normal(0, 0.05, self.K)
            w = project_floored_simplex(base + noise, self.epsilon)
            samples.append(w)
        return samples
    
    def select_candidate(self, observations: List[Tuple[np.ndarray, float]]) -> np.ndarray:
        """Select next candidate using EI approximation."""
        self.build_models(observations)
        
        # Generate candidate pool
        candidates = self.sample_from_model(self.good_weights, self.num_candidates)
        
        # Simple EI approximation: ratio of densities
        # For simplicity, use distance-based density
        best_candidate = candidates[0]
        best_score = -float('inf')
        
        for candidate in candidates:
            # Density in good model (smaller distance = higher density)
            l_x = -min(np.linalg.norm(candidate - g) for g in self.good_weights)
            # Density in bad model
            g_x = -min(np.linalg.norm(candidate - b) for b in self.bad_weights) if self.bad_weights else 0
            
            score = l_x - g_x  # Favor high l(x), low g(x)
            
            if score > best_score:
                best_score = score
                best_candidate = candidate
        
        return best_candidate
    
    def optimize(self) -> Tuple[np.ndarray, float, Dict]:
        """Run TPE optimization."""
        observations = []
        
        # Startup phase: random sampling
        for i in range(self.num_startup):
            if i == 0:
                w = np.ones(self.K) / self.K  # Uniform first
            else:
                w = self.sample_random()
            
            fitness = self.objective(w)
            observations.append((w, fitness))
            
            self.history['evaluations'].append(i)
            self.history['fitness'].append(fitness)
            self.history['weights'].append(w.copy())
        
        # TPE phase
        for i in range(self.num_startup, self.num_evaluations):
            w = self.select_candidate(observations)
            fitness = self.objective(w)
            observations.append((w, fitness))
            
            self.history['evaluations'].append(i)
            self.history['fitness'].append(fitness)
            self.history['weights'].append(w.copy())
        
        # Return best
        best_idx = np.argmin([f for _, f in observations])
        best_weights, best_fitness = observations[best_idx]
        
        return best_weights, best_fitness, self.history


def run_tpe(
    num_tasks: int,
    objective_function: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    num_evaluations: int = 80
) -> Tuple[np.ndarray, float, Dict]:
    """Run TPE search."""
    optimizer = TPEOptimizer(num_tasks, objective_function, rng, num_evaluations)
    return optimizer.optimize()
