"""
Multi-task neural network implementation using NumPy.

Architecture:
- Shared hidden layer (24 units, tanh activation)
- Task-specific output heads
- Full-batch Adam optimizer
- 50 training steps
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class TaskConfig:
    """Configuration for a single task."""
    name: str
    type: str  # 'classification', 'binary_classification', 'regression'
    output_dim: int  # Number of outputs for this task
    
    
class MultiTaskNetwork:
    """
    Multi-task neural network with shared hidden layer.
    
    Architecture:
        Input -> Shared Hidden (24 units, tanh) -> Task Heads
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        task_configs: List[TaskConfig],
        rng: np.random.Generator
    ):
        """
        Initialize network.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer size
            task_configs: List of task configurations
            rng: Random number generator for initialization
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.task_configs = task_configs
        self.num_tasks = len(task_configs)
        
        # Initialize parameters using Xavier/Glorot initialization
        self.params = {}
        
        # Shared layer: input -> hidden
        limit = np.sqrt(6.0 / (input_dim + hidden_dim))
        self.params['W_shared'] = rng.uniform(-limit, limit, (input_dim, hidden_dim))
        self.params['b_shared'] = np.zeros(hidden_dim)
        
        # Task-specific heads
        for i, task_config in enumerate(task_configs):
            limit = np.sqrt(6.0 / (hidden_dim + task_config.output_dim))
            self.params[f'W_task_{i}'] = rng.uniform(-limit, limit, (hidden_dim, task_config.output_dim))
            self.params[f'b_task_{i}'] = np.zeros(task_config.output_dim)
    
    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Forward pass.
        
        Args:
            X: Input data of shape (N, input_dim)
            
        Returns:
            hidden: Hidden activations of shape (N, hidden_dim)
            outputs: List of task outputs
        """
        # Shared layer
        z_hidden = X @ self.params['W_shared'] + self.params['b_shared']
        hidden = np.tanh(z_hidden)
        
        # Task-specific outputs
        outputs = []
        for i in range(self.num_tasks):
            z_out = hidden @ self.params[f'W_task_{i}'] + self.params[f'b_task_{i}']
            outputs.append(z_out)
        
        return hidden, outputs
    
    def compute_loss(
        self,
        X: np.ndarray,
        y_list: List[np.ndarray],
        task_weights: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Compute weighted multi-task loss and per-task losses.
        
        Args:
            X: Input data
            y_list: List of target arrays for each task
            task_weights: Task weight vector
            
        Returns:
            total_loss: Weighted sum of task losses
            task_losses: Individual task losses (before weighting)
        """
        hidden, outputs = self.forward(X)
        
        task_losses = np.zeros(self.num_tasks)
        
        for i, task_config in enumerate(self.task_configs):
            y_true = y_list[i]
            y_pred = outputs[i]
            
            if task_config.type == 'classification':
                # Multi-class cross-entropy
                # Softmax
                exp_scores = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
                probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
                # Cross-entropy
                n = len(y_true)
                log_probs = -np.log(probs[np.arange(n), y_true] + 1e-10)
                task_losses[i] = np.mean(log_probs)
                
            elif task_config.type == 'binary_classification':
                # Binary cross-entropy with sigmoid
                # Sigmoid
                probs = 1 / (1 + np.exp(-y_pred.squeeze()))
                # Binary cross-entropy
                bce = -(y_true * np.log(probs + 1e-10) + (1 - y_true) * np.log(1 - probs + 1e-10))
                task_losses[i] = np.mean(bce)
                
            elif task_config.type == 'regression':
                # Mean squared error
                mse = np.mean((y_pred.squeeze() - y_true) ** 2)
                task_losses[i] = mse
            
            else:
                raise ValueError(f"Unknown task type: {task_config.type}")
        
        total_loss = np.sum(task_weights * task_losses)
        
        return total_loss, task_losses
    
    def backward(
        self,
        X: np.ndarray,
        y_list: List[np.ndarray],
        task_weights: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Backward pass to compute gradients.
        
        Args:
            X: Input data
            y_list: List of target arrays
            task_weights: Task weight vector
            
        Returns:
            Dictionary of gradients for all parameters
        """
        N = X.shape[0]
        hidden, outputs = self.forward(X)
        
        grads = {}
        
        # Initialize gradient for shared hidden layer
        dL_dhidden = np.zeros_like(hidden)
        
        # Backward through each task head
        for i, task_config in enumerate(self.task_configs):
            y_true = y_list[i]
            y_pred = outputs[i]
            w_task = task_weights[i]
            
            if task_config.type == 'classification':
                # Softmax + cross-entropy gradient
                exp_scores = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
                probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
                dL_dz = probs.copy()
                dL_dz[np.arange(N), y_true] -= 1
                dL_dz = dL_dz / N * w_task
                
            elif task_config.type == 'binary_classification':
                # Sigmoid + binary cross-entropy gradient
                probs = 1 / (1 + np.exp(-y_pred.squeeze()))
                dL_dz = ((probs - y_true) / N * w_task).reshape(-1, 1)
                
            elif task_config.type == 'regression':
                # MSE gradient
                dL_dz = (2 * (y_pred.squeeze() - y_true) / N * w_task).reshape(-1, 1)
            
            # Gradients for task head
            grads[f'W_task_{i}'] = hidden.T @ dL_dz
            grads[f'b_task_{i}'] = np.sum(dL_dz, axis=0)
            
            # Accumulate gradient for shared layer
            dL_dhidden += dL_dz @ self.params[f'W_task_{i}'].T
        
        # Backward through tanh activation
        z_hidden = X @ self.params['W_shared'] + self.params['b_shared']
        dtanh = 1 - np.tanh(z_hidden) ** 2
        dL_dz_hidden = dL_dhidden * dtanh
        
        # Gradients for shared layer
        grads['W_shared'] = X.T @ dL_dz_hidden
        grads['b_shared'] = np.sum(dL_dz_hidden, axis=0)
        
        return grads
    
    def get_params_copy(self) -> Dict[str, np.ndarray]:
        """Get a deep copy of parameters."""
        return {k: v.copy() for k, v in self.params.items()}
    
    def set_params(self, params: Dict[str, np.ndarray]):
        """Set parameters from dictionary."""
        self.params = {k: v.copy() for k, v in params.items()}
    
    def predict(self, X: np.ndarray) -> List[np.ndarray]:
        """
        Make predictions for all tasks.
        
        Args:
            X: Input data
            
        Returns:
            List of predictions for each task
        """
        _, outputs = self.forward(X)
        predictions = []
        
        for i, task_config in enumerate(self.task_configs):
            y_pred = outputs[i]
            
            if task_config.type == 'classification':
                # Return class indices
                exp_scores = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
                probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
                pred = np.argmax(probs, axis=1)
                
            elif task_config.type == 'binary_classification':
                # Return binary predictions
                probs = 1 / (1 + np.exp(-y_pred.squeeze()))
                pred = (probs > 0.5).astype(int)
                
            elif task_config.type == 'regression':
                # Return continuous predictions
                pred = y_pred.squeeze()
            
            predictions.append(pred)
        
        return predictions


class AdamOptimizer:
    """
    Adam optimizer implementation.
    """
    
    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 0.02,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8
    ):
        """
        Initialize Adam optimizer.
        
        Args:
            params: Dictionary of parameters to optimize
            lr: Learning rate
            beta1: First moment decay
            beta2: Second moment decay
            epsilon: Numerical stability constant
        """
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        
        # Initialize moment estimates
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0
    
    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]):
        """
        Perform one optimization step.
        
        Args:
            params: Current parameters (updated in-place)
            grads: Gradients
        """
        self.t += 1
        
        for key in params.keys():
            # Update biased first moment estimate
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            
            # Update biased second raw moment estimate
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grads[key] ** 2)
            
            # Compute bias-corrected moment estimates
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            
            # Update parameters
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)


def train_network(
    network: MultiTaskNetwork,
    X_train: np.ndarray,
    y_train_list: List[np.ndarray],
    task_weights: np.ndarray,
    num_steps: int = 50,
    lr: float = 0.02
) -> Dict[str, List[float]]:
    """
    Train network with Adam optimizer.
    
    Args:
        network: Network to train
        X_train: Training inputs
        y_train_list: List of training targets
        task_weights: Task weights
        num_steps: Number of optimization steps
        lr: Learning rate
        
    Returns:
        Dictionary of training history
    """
    optimizer = AdamOptimizer(network.params, lr=lr)
    
    history = {
        'total_loss': [],
        'task_losses': [[] for _ in range(network.num_tasks)]
    }
    
    for step in range(num_steps):
        # Compute loss and gradients
        total_loss, task_losses = network.compute_loss(X_train, y_train_list, task_weights)
        grads = network.backward(X_train, y_train_list, task_weights)
        
        # Update parameters
        optimizer.step(network.params, grads)
        
        # Record history
        history['total_loss'].append(total_loss)
        for i, loss in enumerate(task_losses):
            history['task_losses'][i].append(loss)
    
    return history
