"""
Logging utilities for experiment tracking.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def setup_logger(name: str, log_file: Path = None, level=logging.INFO) -> logging.Logger:
    """
    Setup logger with console and optional file output.
    
    Args:
        name: Logger name
        log_file: Optional path to log file
        level: Logging level
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers = []  # Clear any existing handlers
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(console_formatter)
        logger.addHandler(file_handler)
    
    return logger


def log_experiment_start(logger: logging.Logger, benchmark: str, seed: int, method: str):
    """Log experiment start."""
    logger.info(f"=" * 80)
    logger.info(f"Starting Experiment")
    logger.info(f"Benchmark: {benchmark}")
    logger.info(f"Seed: {seed}")
    logger.info(f"Method: {method}")
    logger.info(f"Timestamp: {datetime.now().isoformat()}")
    logger.info(f"=" * 80)


def log_experiment_end(logger: logging.Logger, success: bool, runtime: float):
    """Log experiment end."""
    status = "SUCCESS" if success else "FAILED"
    logger.info(f"=" * 80)
    logger.info(f"Experiment {status}")
    logger.info(f"Runtime: {runtime:.2f} seconds")
    logger.info(f"Timestamp: {datetime.now().isoformat()}")
    logger.info(f"=" * 80)


def save_json(data: Dict[str, Any], filepath: Path):
    """
    Save dictionary to JSON file.
    
    Args:
        data: Dictionary to save
        filepath: Output path
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: Path) -> Dict[str, Any]:
    """
    Load dictionary from JSON file.
    
    Args:
        filepath: Input path
        
    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


class ExperimentLogger:
    """
    Structured experiment logger for tracking runs.
    """
    
    def __init__(self, results_dir: Path):
        """
        Initialize experiment logger.
        
        Args:
            results_dir: Root directory for results
        """
        self.results_dir = Path(results_dir)
        self.logs_dir = self.results_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
    
    def get_log_file(self, benchmark: str, seed: int, method: str) -> Path:
        """Get log file path for a specific run."""
        return self.logs_dir / f"{benchmark}_seed{seed:02d}_{method}.log"
    
    def create_logger(self, benchmark: str, seed: int, method: str) -> logging.Logger:
        """Create logger for a specific run."""
        log_file = self.get_log_file(benchmark, seed, method)
        logger_name = f"{benchmark}_{seed}_{method}"
        return setup_logger(logger_name, log_file)
