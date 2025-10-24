import os
import random
import time
import torch
import numpy as np
from typing import Optional

try:
    from rich.console import Console
    from rich.text import Text
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None


def seed_everything(seed: int) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> str:
    """
    Get the best available device for computation.
    
    Returns:
        Device string: 'cuda', 'mps', or 'cpu'
    """
    if torch.cuda.is_available():
        return 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'


def log(message: str, level: str = "INFO") -> None:
    """
    Log a message with timestamp and optional rich formatting.
    
    Args:
        message: Message to log
        level: Log level (INFO, WARN, ERROR)
    """
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    
    if RICH_AVAILABLE and console is not None:
        # Use rich for pretty printing
        level_colors = {
            "INFO": "green",
            "WARN": "yellow", 
            "ERROR": "red",
            "DEBUG": "blue"
        }
        color = level_colors.get(level, "white")
        
        text = Text()
        text.append(f"[{timestamp}] ", style="dim")
        text.append(f"[{level}] ", style=f"bold {color}")
        text.append(message)
        
        console.print(text)
    else:
        # Fallback to simple print
        print(f"[{timestamp}] [{level}] {message}")


def format_time(seconds: float) -> str:
    """
    Format time duration in a human-readable format.
    
    Args:
        seconds: Time duration in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the total number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Total number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: torch.nn.Module) -> float:
    """
    Calculate the memory size of a model in megabytes.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


def ensure_dir(directory: str) -> None:
    """
    Ensure a directory exists, create it if it doesn't.
    
    Args:
        directory: Directory path to create
    """
    os.makedirs(directory, exist_ok=True)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict,
    iteration: int,
    loss: float,
    path: str,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
) -> None:
    """
    Save a training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state to save
        config: Model configuration
        iteration: Current training iteration
        loss: Current loss value
        path: Path to save checkpoint
        scheduler: Optional learning rate scheduler
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
        'iteration': iteration,
        'loss': loss,
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    torch.save(checkpoint, path)
    log(f"Checkpoint saved to {path}")


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: str = 'cpu'
) -> dict:
    """
    Load a training checkpoint.
    
    Args:
        path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        device: Device to load checkpoint on
        
    Returns:
        Checkpoint dictionary with metadata
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found at {path}")
    
    checkpoint = torch.load(path, map_location=device)
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load optimizer state if provided
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Load scheduler state if provided
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    log(f"Checkpoint loaded from {path}")
    return checkpoint


def print_model_info(model: torch.nn.Module, config: dict) -> None:
    """
    Print detailed information about the model.
    
    Args:
        model: PyTorch model
        config: Model configuration
    """
    param_count = count_parameters(model)
    model_size = get_model_size_mb(model)
    
    log("=" * 50)
    log("MODEL INFORMATION")
    log("=" * 50)
    log(f"Architecture: {config.get('n_layer', 'N/A')} layers, {config.get('n_head', 'N/A')} heads")
    log(f"Embedding dimension: {config.get('n_embd', 'N/A')}")
    log(f"Block size: {config.get('block_size', 'N/A')}")
    log(f"Vocabulary size: {getattr(model, 'vocab_size', 'N/A')}")
    log(f"Total parameters: {param_count:,}")
    log(f"Model size: {model_size:.2f} MB")
    log("=" * 50)


def estimate_memory_usage(batch_size: int, seq_len: int, vocab_size: int, n_embd: int) -> dict:
    """
    Estimate memory usage for training.
    
    Args:
        batch_size: Batch size
        seq_len: Sequence length
        vocab_size: Vocabulary size
        n_embd: Embedding dimension
        
    Returns:
        Dictionary with memory estimates in MB
    """
    # Rough estimates (in bytes)
    input_size = batch_size * seq_len * 4  # int32
    output_size = batch_size * seq_len * vocab_size * 4  # float32
    embedding_size = batch_size * seq_len * n_embd * 4  # float32
    
    # Convert to MB
    estimates = {
        'input_mb': input_size / 1024 / 1024,
        'output_mb': output_size / 1024 / 1024,
        'embedding_mb': embedding_size / 1024 / 1024,
        'total_mb': (input_size + output_size + embedding_size) / 1024 / 1024
    }
    
    return estimates


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    # Test device detection
    device = get_device()
    print(f"Best device: {device}")
    
    # Test logging
    log("This is an info message")
    log("This is a warning", "WARN")
    log("This is an error", "ERROR")
    
    # Test time formatting
    print(f"30 seconds: {format_time(30)}")
    print(f"90 seconds: {format_time(90)}")
    print(f"3700 seconds: {format_time(3700)}")
    
    # Test memory estimation
    estimates = estimate_memory_usage(32, 128, 65, 128)
    print(f"Memory estimates: {estimates}")
    
    # Test seeding
    seed_everything(42)
    print(f"Random number after seeding: {random.random()}")
    
    print("All tests passed!")