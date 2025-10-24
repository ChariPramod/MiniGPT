import torch
from typing import Tuple

# Small Shakespeare excerpt for offline use
SHAKESPEARE_TEXT = """
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause—there's the respect
That makes calamity of so long life.
For who would bear the whips and scorns of time,
Th'oppressor's wrong, the proud man's contumely,
The pangs of dispriz'd love, the law's delay,
The insolence of office, and the spurns
That patient merit of th'unworthy takes,
When he himself might his quietus make
With a bare bodkin? Who would fardels bear,
To grunt and sweat under a weary life,
But that the dread of something after death,
The undiscover'd country, from whose bourn
No traveller returns, puzzles the will,
And makes us rather bear those ills we have
Than fly to others that we know not of?
Thus conscience does make cowards of us all,
And thus the native hue of resolution
Is sicklied o'er with the pale cast of thought,
And enterprises of great pitch and moment
With this regard their currents turn awry
And lose the name of action.
"""


class CharacterTokenizer:
    """Simple character-level tokenizer for the Shakespeare text."""
    
    def __init__(self, text: str):
        # Build vocabulary from the text
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        
        # Create character to integer mappings
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
    
    def encode(self, text: str) -> torch.LongTensor:
        """Convert string to tensor of integers."""
        return torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
    
    def decode(self, tokens: torch.LongTensor) -> str:
        """Convert tensor of integers back to string."""
        return ''.join([self.itos[int(t)] for t in tokens])


def prepare_data(text: str = SHAKESPEARE_TEXT, train_split: float = 0.9) -> Tuple[torch.LongTensor, torch.LongTensor, CharacterTokenizer]:
    """
    Prepare training and validation data.
    
    Args:
        text: Raw text string
        train_split: Fraction of data to use for training
    
    Returns:
        train_data: Training tokens
        val_data: Validation tokens
        tokenizer: Character tokenizer
    """
    tokenizer = CharacterTokenizer(text)
    data = tokenizer.encode(text)
    
    # Split into train and validation
    n = int(train_split * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    return train_data, val_data, tokenizer


def get_batch(data: torch.LongTensor, block_size: int, batch_size: int, device: str = 'cpu') -> Tuple[torch.LongTensor, torch.LongTensor]:
    """
    Generate a batch of data for training.
    
    Args:
        data: Token data
        block_size: Sequence length
        batch_size: Number of sequences in batch
        device: Device to place tensors on
    
    Returns:
        x: Input sequences of shape (batch_size, block_size)
        y: Target sequences of shape (batch_size, block_size)
    """
    # Ensure we don't go out of bounds
    max_start = len(data) - block_size
    if max_start <= 0:
        # Handle case where data is shorter than block_size
        ix = torch.zeros(batch_size, dtype=torch.long)
        x = data[:min(block_size, len(data))].unsqueeze(0).repeat(batch_size, 1)
        if len(data) > 1:
            y = data[1:min(block_size + 1, len(data))].unsqueeze(0).repeat(batch_size, 1)
        else:
            y = torch.zeros_like(x)
        # Pad if necessary
        if x.size(1) < block_size:
            padding = torch.zeros(batch_size, block_size - x.size(1), dtype=torch.long)
            x = torch.cat([x, padding], dim=1)
            y = torch.cat([y, padding], dim=1)
    else:
        # Sample random starting positions
        ix = torch.randint(max_start, (batch_size,))
        x = torch.stack([data[i:i+block_size] for i in ix])
        y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    
    return x.to(device), y.to(device)


if __name__ == "__main__":
    # Test the tokenizer and data preparation
    train_data, val_data, tokenizer = prepare_data()
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Training data length: {len(train_data)}")
    print(f"Validation data length: {len(val_data)}")
    
    # Test encoding/decoding
    sample_text = "Hello world"
    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded)
    print(f"Original: '{sample_text}'")
    print(f"Encoded: {encoded}")
    print(f"Decoded: '{decoded}'")
    
    # Test batch generation
    x, y = get_batch(train_data, block_size=16, batch_size=4)
    print(f"Batch x shape: {x.shape}")
    print(f"Batch y shape: {y.shape}")