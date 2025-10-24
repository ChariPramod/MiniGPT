import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention module.
    Implements scaled dot-product attention with causal masking.
    """
    
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1, block_size: int = 128):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        
        self.n_head = n_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head
        
        # Q, K, V projections for all heads in a batch
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        
        # Output projection
        self.proj = nn.Linear(n_embd, n_embd)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
        # Causal mask - registered as buffer so it's saved with the model
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(1, 1, block_size, block_size)) == 1
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()  # batch_size, sequence_length, embedding_dim
        
        # Calculate Q, K, V for all heads in batch and split heads
        qkv = self.qkv(x)  # (B, T, 3 * n_embd)
        q, k, v = qkv.chunk(3, dim=-1)  # Each is (B, T, n_embd)
        
        # Reshape for multi-head attention: (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        # (B, n_head, T, head_dim) @ (B, n_head, head_dim, T) -> (B, n_head, T, T)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        
        # Apply causal mask - mask out future positions
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        
        # Softmax and dropout on attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        # (B, n_head, T, T) @ (B, n_head, T, head_dim) -> (B, n_head, T, head_dim)
        out = attn_weights @ v
        
        # Concatenate heads: (B, n_head, T, head_dim) -> (B, T, n_embd)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        # Final projection and dropout
        out = self.proj(out)
        out = self.proj_dropout(out)
        
        return out


class MLP(nn.Module):
    """
    Multi-layer perceptron with GELU activation.
    Standard transformer feedforward network with 4x expansion.
    """
    
    def __init__(self, n_embd: int, dropout: float = 0.1):
        super().__init__()
        # 4x expansion factor is standard in transformers
        hidden_dim = 4 * n_embd
        
        self.fc1 = nn.Linear(n_embd, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_embd)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)  # GELU activation
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """
    Transformer block with pre-layer normalization.
    Consists of self-attention followed by MLP, both with residual connections.
    """
    
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1, block_size: int = 128):
        super().__init__()
        # Pre-layer normalization (GPT-2 style)
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout, block_size)
        
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention with residual connection
        x = x + self.attn(self.ln1(x))
        
        # MLP with residual connection
        x = x + self.mlp(self.ln2(x))
        
        return x


class TinyTransformer(nn.Module):
    """
    Tiny GPT-style transformer for character-level language modeling.
    
    Architecture:
    - Token embeddings + positional embeddings
    - Stack of transformer blocks
    - Final layer norm + linear head
    - Weight tying between token embeddings and output head
    """
    
    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 128,
        n_head: int = 2,
        n_layer: int = 2,
        block_size: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.block_size = block_size
        
        # Token and position embeddings
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, dropout, block_size)
            for _ in range(n_layer)
        ])
        
        # Final layer norm and output head
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Weight tying: share weights between token embeddings and output head
        self.head.weight = self.tok_emb.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights using normal distribution."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None) -> tuple:
        """
        Forward pass through the model.
        
        Args:
            idx: Input token indices of shape (B, T)
            targets: Target token indices of shape (B, T) for training
        
        Returns:
            logits: Output logits of shape (B, T, vocab_size)
            loss: Cross-entropy loss (if targets provided)
        """
        B, T = idx.size()
        
        # Ensure sequence length doesn't exceed block size
        assert T <= self.block_size, f"Sequence length {T} exceeds block size {self.block_size}"
        
        # Token embeddings
        tok_emb = self.tok_emb(idx)  # (B, T, n_embd)
        
        # Position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)  # (T,)
        pos_emb = self.pos_emb(pos)  # (T, n_embd)
        
        # Combine embeddings
        x = tok_emb + pos_emb  # (B, T, n_embd)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm and head
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size)
        
        # Calculate loss if targets provided
        loss = None
        if targets is not None:
            # Flatten for cross-entropy loss
            logits_flat = logits.view(-1, logits.size(-1))  # (B*T, vocab_size)
            targets_flat = targets.view(-1)  # (B*T,)
            loss = F.cross_entropy(logits_flat, targets_flat)
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int = None) -> torch.Tensor:
        """
        Generate new tokens autoregressively.
        
        Args:
            idx: Starting token indices of shape (B, T)
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k tokens
        
        Returns:
            Generated sequence of shape (B, T + max_new_tokens)
        """
        self.eval()
        
        for _ in range(max_new_tokens):
            # Crop context to block_size if needed
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            
            # Forward pass
            logits, _ = self(idx_cond)
            
            # Get logits for the last position
            logits = logits[:, -1, :] / temperature  # (B, vocab_size)
            
            # Optionally apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Sample from the distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            
            # Append to sequence
            idx = torch.cat([idx, idx_next], dim=1)  # (B, T + 1)
        
        return idx
    
    def get_num_params(self) -> int:
        """Return the number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    # Test the model
    vocab_size = 65
    model = TinyTransformer(vocab_size=vocab_size, n_embd=128, n_head=2, n_layer=2)
    
    print(f"Model parameters: {model.get_num_params():,}")
    
    # Test forward pass
    batch_size, seq_len = 4, 32
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits, loss = model(x, x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Test generation
    start_tokens = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(start_tokens, max_new_tokens=10)
    print(f"Generated shape: {generated.shape}")
    print(f"Generated tokens: {generated[0].tolist()}")