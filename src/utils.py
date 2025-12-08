"""
Utility functions for visualization, logging, and metrics
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from typing import Dict, List
import torch


def save_results(results: Dict, save_path: Path):
    """Save results to JSON file"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy arrays to lists for JSON serialization
    json_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            json_results[key] = value.tolist()
        elif isinstance(value, (np.int64, np.int32, np.float64, np.float32)):
            json_results[key] = float(value)
        else:
            json_results[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(json_results, f, indent=2)


def load_results(load_path: Path) -> Dict:
    """Load results from JSON file"""
    with open(load_path, 'r') as f:
        return json.load(f)


def setup_logging(log_dir: Path):
    """Setup logging directory"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def get_device() -> torch.device:
    """Get available device"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_summary_table(results: Dict, save_path: Path):
    """Create a summary table of results"""
    # This can be extended to create markdown tables or CSV files
    pass

