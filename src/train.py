import os
import time
import math
import torch
import torch.nn as nn
from typing import Dict, Tuple

from .config import Config
from .data import prepare_data, get_batch
from .model import TinyTransformer
from .utils import (
    seed_everything, get_device, log, format_time, count_parameters,
    ensure_dir, save_checkpoint, load_checkpoint, print_model_info
)

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def estimate_loss(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    config: Config
) -> Dict[str, float]:
    """
    Estimate training and validation loss by averaging over multiple batches.
    
    Args:
        model: The model to evaluate
        train_data: Training data
        val_data: Validation data
        config: Configuration object
        
    Returns:
        Dictionary with 'train' and 'val' loss values
    """
    model.eval()
    losses = {}
    
    for split, data in [('train', train_data), ('val', val_data)]:
        total_loss = 0.0
        num_batches = min(config.eval_iters, len(data) // config.block_size)
        
        with torch.no_grad():
            for _ in range(num_batches):
                x, y = get_batch(data, config.block_size, config.batch_size, config.device)
                _, loss = model(x, y)
                total_loss += loss.item()
        
        losses[split] = total_loss / num_batches if num_batches > 0 else float('inf')
    
    model.train()
    return losses


def get_lr(iteration: int, config: Config) -> float:
    """
    Get learning rate with optional cosine annealing schedule.
    
    Args:
        iteration: Current training iteration
        config: Configuration object
        
    Returns:
        Learning rate for this iteration
    """
    if not config.use_scheduler:
        return config.lr
    
    # Cosine annealing with warmup
    warmup_iters = config.max_iters // 10  # 10% warmup
    
    if iteration < warmup_iters:
        # Linear warmup
        return config.lr * iteration / warmup_iters
    else:
        # Cosine decay
        decay_ratio = (iteration - warmup_iters) / (config.max_iters - warmup_iters)
        decay_ratio = min(decay_ratio, 1.0)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return config.lr * coeff


def train(config: Config) -> None:
    """
    Main training function.
    
    Args:
        config: Configuration object
    """
    log("Starting training...")
    
    # Set up reproducibility
    seed_everything(config.seed)
    
    # Prepare data
    log("Preparing data...")
    train_data, val_data, tokenizer = prepare_data()
    vocab_size = tokenizer.vocab_size
    
    log(f"Vocabulary size: {vocab_size}")
    log(f"Training data length: {len(train_data)}")
    log(f"Validation data length: {len(val_data)}")
    
    # Create model
    log("Creating model...")
    model_config = config.get_model_config()
    model_config['vocab_size'] = vocab_size
    
    model = TinyTransformer(**model_config)
    model = model.to(config.device)
    
    # Print model information
    print_model_info(model, model_config)
    
    # Set up optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    
    # Set up scheduler if requested
    scheduler = None
    if config.use_scheduler:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda iter: get_lr(iter, config) / config.lr
        )
    
    # Set up wandb if requested
    if config.use_wandb and WANDB_AVAILABLE:
        wandb.init(
            project=config.project_name,
            name=config.run_name,
            config=config.__dict__
        )
        wandb.watch(model)
    elif config.use_wandb and not WANDB_AVAILABLE:
        log("wandb requested but not available. Install with: pip install wandb", "WARN")
    
    # Create checkpoint directory
    ensure_dir(config.checkpoint_dir)
    
    # Resume training if requested
    start_iter = 0
    best_val_loss = float('inf')
    
    if config.resume:
        checkpoint_path = os.path.join(config.checkpoint_dir, 'latest.ckpt')
        if os.path.exists(checkpoint_path):
            checkpoint = load_checkpoint(checkpoint_path, model, optimizer, scheduler, config.device)
            start_iter = checkpoint['iteration']
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            log(f"Resumed training from iteration {start_iter}")
        else:
            log("No checkpoint found for resume, starting from scratch", "WARN")
    
    # Training loop
    log("Starting training loop...")
    start_time = time.time()
    
    for iter_num in range(start_iter, config.max_iters):
        # Get batch
        x, y = get_batch(train_data, config.block_size, config.batch_size, config.device)
        
        # Forward pass
        logits, loss = model(x, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update parameters
        optimizer.step()
        
        # Update scheduler
        if scheduler is not None:
            scheduler.step()
        
        # Evaluation and logging
        if iter_num % config.eval_interval == 0 or iter_num == config.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, config)
            elapsed = time.time() - start_time
            
            # Get current learning rate
            current_lr = optimizer.param_groups[0]['lr']
            
            log(f"Iter {iter_num:4d} | "
                f"Train loss: {losses['train']:.4f} | "
                f"Val loss: {losses['val']:.4f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {format_time(elapsed)}")
            
            # Log to wandb
            if config.use_wandb and WANDB_AVAILABLE:
                wandb.log({
                    'iteration': iter_num,
                    'train_loss': losses['train'],
                    'val_loss': losses['val'],
                    'learning_rate': current_lr,
                    'elapsed_time': elapsed
                })
            
            # Save best checkpoint
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                best_checkpoint = {
                    'model_state_dict': model.state_dict(),
                    'config': model_config,
                    'iteration': iter_num,
                    'train_loss': losses['train'],
                    'val_loss': losses['val'],
                    'vocab_size': vocab_size,
                    'tokenizer_stoi': tokenizer.stoi,
                    'tokenizer_itos': tokenizer.itos
                }
                
                best_path = os.path.join(config.checkpoint_dir, 'best.ckpt')
                torch.save(best_checkpoint, best_path)
                log(f"New best model saved! Val loss: {best_val_loss:.4f}")
            
            # Save latest checkpoint (for resuming)
            if config.resume:
                latest_checkpoint = {
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'config': model_config,
                    'iteration': iter_num + 1,
                    'best_val_loss': best_val_loss,
                    'vocab_size': vocab_size,
                    'tokenizer_stoi': tokenizer.stoi,
                    'tokenizer_itos': tokenizer.itos
                }
                
                if scheduler is not None:
                    latest_checkpoint['scheduler_state_dict'] = scheduler.state_dict()
                
                latest_path = os.path.join(config.checkpoint_dir, 'latest.ckpt')
                torch.save(latest_checkpoint, latest_path)
    
    # Final results
    total_time = time.time() - start_time
    log("=" * 50)
    log("TRAINING COMPLETE")
    log("=" * 50)
    log(f"Total training time: {format_time(total_time)}")
    log(f"Best validation loss: {best_val_loss:.4f}")
    log(f"Checkpoints saved to: {config.checkpoint_dir}")
    log("=" * 50)
    
    # Finish wandb run
    if config.use_wandb and WANDB_AVAILABLE:
        wandb.finish()


def main():
    """Main entry point for training script."""
    config = Config.from_cli()
    
    log("Configuration:")
    log(str(config))
    log("")
    
    # Verify device
    if config.device not in ['cpu', 'cuda', 'mps']:
        log(f"Invalid device: {config.device}. Using auto-detected device.", "WARN")
        config.device = get_device()
    
    log(f"Using device: {config.device}")
    
    if config.device == 'cuda' and not torch.cuda.is_available():
        log("CUDA requested but not available. Falling back to CPU.", "WARN")
        config.device = 'cpu'
    
    # Start training
    train(config)


if __name__ == "__main__":
    main()