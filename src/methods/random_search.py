"""Random search baseline."""
import numpy as np
from typing import Callable, Tuple, Dict
import sys
sys.path.append('..')
from src.utils.simplex_projection import project_floored_simplex, get_weight_floor


def run_random_search(
    num_tasks: int,
    objective_function: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    num_evaluations: int = 80
) -> Tuple[np.ndarray, float, Dict]:
    """
    Random search over floored simplex.
    
    Args:
        num_tasks: Number of tasks
        objective_function: f(w) -> fitness
        rng: Random generator
        num_evaluations: Budget (default 80)
        
    Returns:
        best_weights, best_fitness, history
    """
    epsilon = get_weight_floor(num_tasks)
    
    best_weights = None
    best_fitness = float('inf')
    
    history = {
        'evaluations': [],
        'fitness': [],
        'weights': []
    }
    
    for i in range(num_evaluations):
        if i == 0:
            # First candidate: uniform
            w = np.ones(num_tasks) / num_tasks
        else:
            # Sample from Dirichlet and project
            w = rng.dirichlet(np.ones(num_tasks))
            w = project_floored_simplex(w, epsilon)
        
        fitness = objective_function(w)
        
        history['evaluations'].append(i)
        history['fitness'].append(fitness)
        history['weights'].append(w.copy())
        
        if fitness < best_fitness:
            best_fitness = fitness
            best_weights = w.copy()
    
    return best_weights, best_fitness, history
