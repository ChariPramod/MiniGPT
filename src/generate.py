import os
import torch
from typing import Optional

from .config import Config
from .data import CharacterTokenizer
from .model import TinyTransformer
from .utils import log, seed_everything


def load_model_and_tokenizer(checkpoint_path: str, device: str = 'cpu') -> tuple[TinyTransformer, CharacterTokenizer]:
    """
    Load a trained model and tokenizer from checkpoint.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to load the model on
        
    Returns:
        Loaded model and tokenizer
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    
    log(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract model configuration
    model_config = checkpoint['config']
    vocab_size = checkpoint['vocab_size']
    
    # Create model
    model = TinyTransformer(vocab_size=vocab_size, **model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Create tokenizer
    tokenizer = CharacterTokenizer.__new__(CharacterTokenizer)
    tokenizer.stoi = checkpoint['tokenizer_stoi']
    tokenizer.itos = checkpoint['tokenizer_itos']
    tokenizer.vocab_size = vocab_size
    
    log(f"Model loaded successfully!")
    log(f"Model parameters: {model.get_num_params():,}")
    log(f"Vocabulary size: {vocab_size}")
    
    return model, tokenizer


def generate_text(
    model: TinyTransformer,
    tokenizer: CharacterTokenizer,
    start_text: str = "",
    num_tokens: int = 400,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    device: str = 'cpu'
) -> str:
    """
    Generate text using the trained model.
    
    Args:
        model: Trained transformer model
        tokenizer: Character tokenizer
        start_text: Starting text (empty string starts with token 0)
        num_tokens: Number of tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_k: Top-k sampling (None for no filtering)
        device: Device to run generation on
        
    Returns:
        Generated text string
    """
    model.eval()
    
    # Prepare starting tokens
    if start_text:
        # Encode the starting text
        start_tokens = tokenizer.encode(start_text)
        if len(start_tokens) == 0:
            log("Starting text contains unknown characters, using empty start", "WARN")
            start_tokens = torch.tensor([0], dtype=torch.long)
    else:
        # Start with token 0 (usually a common character like space or newline)
        start_tokens = torch.tensor([0], dtype=torch.long)
    
    # Add batch dimension and move to device
    idx = start_tokens.unsqueeze(0).to(device)  # (1, T)
    
    log(f"Starting generation with {len(start_tokens)} tokens...")
    log(f"Temperature: {temperature}, Top-k: {top_k}")
    
    # Generate tokens
    with torch.no_grad():
        generated_idx = model.generate(
            idx,
            max_new_tokens=num_tokens,
            temperature=temperature,
            top_k=top_k
        )
    
    # Decode the generated tokens
    generated_tokens = generated_idx[0].cpu()  # Remove batch dimension
    generated_text = tokenizer.decode(generated_tokens)
    
    return generated_text


def main():
    """Main entry point for generation script."""
    config = Config.from_cli()
    
    # Check if checkpoint path is provided
    if not hasattr(config, 'ckpt_path') or config.ckpt_path is None:
        log("Error: No checkpoint path provided!", "ERROR")
        log("Usage: python -m src.generate --ckpt_path checkpoints/best.ckpt [options]")
        log("Options:")
        log("  --tokens NUM        Number of tokens to generate (default: 400)")
        log("  --start TEXT        Starting text (default: empty)")
        log("  --temperature TEMP  Sampling temperature (default: 1.0)")
        log("  --top_k K          Top-k sampling (default: None)")
        return
    
    # Set up reproducibility
    seed_everything(config.seed)
    
    # Determine device
    if torch.cuda.is_available() and config.device == 'cuda':
        device = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and config.device == 'mps':
        device = 'mps'
    else:
        device = 'cpu'
    
    log(f"Using device: {device}")
    
    try:
        # Load model and tokenizer
        model, tokenizer = load_model_and_tokenizer(config.ckpt_path, device)
        
        # Get generation parameters
        start_text = getattr(config, 'start_text', "")
        num_tokens = config.generate_tokens
        temperature = config.temperature
        top_k = config.top_k
        
        log(f"Generating {num_tokens} tokens...")
        if start_text:
            log(f"Starting text: '{start_text}'")
        
        # Generate text
        generated_text = generate_text(
            model=model,
            tokenizer=tokenizer,
            start_text=start_text,
            num_tokens=num_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device
        )
        
        # Print results
        print("\n" + "="*50)
        print("SAMPLE")
        print("="*50)
        print(generated_text)
        print("="*50)
        
    except FileNotFoundError as e:
        log(str(e), "ERROR")
        log("Make sure you have trained a model first:", "ERROR")
        log("  python -m src.train", "ERROR")
    except Exception as e:
        log(f"Error during generation: {e}", "ERROR")
        raise


if __name__ == "__main__":
    main()