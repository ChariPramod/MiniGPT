import argparse
import torch
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    """Configuration class for the tiny transformer model and training."""
    
    # Model architecture
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 128
    block_size: int = 128
    dropout: float = 0.1
    
    # Training hyperparameters
    batch_size: int = 32
    max_iters: int = 1200
    lr: float = 3e-3
    
    # Evaluation
    eval_interval: int = 200
    eval_iters: int = 100
    
    # Generation
    generate_tokens: int = 400
    temperature: float = 1.0
    top_k: Optional[int] = None
    
    # System
    seed: int = 1337
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Paths and logging
    checkpoint_dir: str = "checkpoints"
    
    # Optional features (disabled by default)
    use_wandb: bool = False
    project_name: str = "tiny-transformer"
    run_name: Optional[str] = None
    use_scheduler: bool = False
    grad_ckpt: bool = False
    resume: bool = False
    
    @classmethod
    def from_cli(cls) -> 'Config':
        """Create config from command line arguments."""
        parser = argparse.ArgumentParser(description='Tiny Transformer Training')
        
        # Model architecture
        parser.add_argument('--n_layer', type=int, default=cls.n_layer,
                          help='Number of transformer layers')
        parser.add_argument('--n_head', type=int, default=cls.n_head,
                          help='Number of attention heads')
        parser.add_argument('--n_embd', type=int, default=cls.n_embd,
                          help='Embedding dimension')
        parser.add_argument('--block_size', type=int, default=cls.block_size,
                          help='Maximum sequence length')
        parser.add_argument('--dropout', type=float, default=cls.dropout,
                          help='Dropout rate')
        
        # Training hyperparameters
        parser.add_argument('--batch_size', type=int, default=cls.batch_size,
                          help='Batch size for training')
        parser.add_argument('--max_iters', type=int, default=cls.max_iters,
                          help='Maximum number of training iterations')
        parser.add_argument('--lr', type=float, default=cls.lr,
                          help='Learning rate')
        
        # Evaluation
        parser.add_argument('--eval_interval', type=int, default=cls.eval_interval,
                          help='Evaluation interval in iterations')
        parser.add_argument('--eval_iters', type=int, default=cls.eval_iters,
                          help='Number of iterations for evaluation')
        
        # Generation
        parser.add_argument('--generate_tokens', type=int, default=cls.generate_tokens,
                          help='Number of tokens to generate')
        parser.add_argument('--temperature', type=float, default=cls.temperature,
                          help='Sampling temperature for generation')
        parser.add_argument('--top_k', type=int, default=cls.top_k,
                          help='Top-k sampling (None for no filtering)')
        
        # System
        parser.add_argument('--seed', type=int, default=cls.seed,
                          help='Random seed')
        parser.add_argument('--device', type=str, default=cls.device,
                          help='Device to use (cpu, cuda, mps)')
        
        # Paths
        parser.add_argument('--checkpoint_dir', type=str, default=cls.checkpoint_dir,
                          help='Directory to save checkpoints')
        
        # Optional features
        parser.add_argument('--use_wandb', action='store_true',
                          help='Use Weights & Biases for logging')
        parser.add_argument('--project_name', type=str, default=cls.project_name,
                          help='W&B project name')
        parser.add_argument('--run_name', type=str, default=cls.run_name,
                          help='W&B run name')
        parser.add_argument('--use_scheduler', action='store_true',
                          help='Use cosine learning rate scheduler')
        parser.add_argument('--grad_ckpt', action='store_true',
                          help='Use gradient checkpointing to save memory')
        parser.add_argument('--resume', action='store_true',
                          help='Resume training from latest checkpoint')
        
        # Generation-specific args
        parser.add_argument('--ckpt_path', type=str,
                          help='Path to checkpoint for generation')
        parser.add_argument('--tokens', type=int,
                          help='Number of tokens to generate (alias for generate_tokens)')
        parser.add_argument('--start', type=str, default="",
                          help='Starting text for generation')
        
        args = parser.parse_args()
        
        # Handle aliases
        if args.tokens is not None:
            args.generate_tokens = args.tokens
        
        # Create config from parsed args
        config = cls()
        for key, value in vars(args).items():
            if hasattr(config, key) and value is not None:
                setattr(config, key, value)
        
        # Store additional args that aren't in the config class
        config.ckpt_path = getattr(args, 'ckpt_path', None)
        config.start_text = getattr(args, 'start', "")
        
        return config
    
    def get_model_config(self) -> dict:
        """Get model-specific configuration parameters."""
        return {
            'n_layer': self.n_layer,
            'n_head': self.n_head,
            'n_embd': self.n_embd,
            'block_size': self.block_size,
            'dropout': self.dropout,
        }
    
    def __str__(self) -> str:
        """String representation of the config."""
        lines = [f"{self.__class__.__name__}:"]
        for key, value in self.__dict__.items():
            if not key.startswith('_'):
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)


if __name__ == "__main__":
    # Test config creation
    config = Config()
    print("Default config:")
    print(config)
    print()
    
    print("Model config:")
    print(config.get_model_config())
    print()
    
    # Test CLI parsing (with empty args)
    import sys
    sys.argv = ['config.py']  # Reset args for testing
    config_cli = Config.from_cli()
    print("Config from CLI (defaults):")
    print(config_cli)