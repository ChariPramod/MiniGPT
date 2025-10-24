import torch
import pytest
from src.model import TinyTransformer, CausalSelfAttention, MLP, Block


class TestModelShapes:
    """Test tensor shapes through the model components."""
    
    @pytest.fixture
    def config(self):
        """Model configuration for testing."""
        return {
            'vocab_size': 65,
            'n_embd': 128,
            'n_head': 4,
            'n_layer': 2,
            'block_size': 64,
            'dropout': 0.1
        }
    
    @pytest.fixture
    def batch_config(self):
        """Batch configuration for testing."""
        return {
            'batch_size': 8,
            'seq_len': 32
        }
    
    def test_causal_self_attention_shapes(self, config, batch_config):
        """Test CausalSelfAttention forward pass shapes."""
        attention = CausalSelfAttention(
            n_embd=config['n_embd'],
            n_head=config['n_head'],
            dropout=config['dropout'],
            block_size=config['block_size']
        )
        
        B, T, C = batch_config['batch_size'], batch_config['seq_len'], config['n_embd']
        x = torch.randn(B, T, C)
        
        output = attention(x)
        
        assert output.shape == (B, T, C), f"Expected shape {(B, T, C)}, got {output.shape}"
    
    def test_mlp_shapes(self, config, batch_config):
        """Test MLP forward pass shapes."""
        mlp = MLP(n_embd=config['n_embd'], dropout=config['dropout'])
        
        B, T, C = batch_config['batch_size'], batch_config['seq_len'], config['n_embd']
        x = torch.randn(B, T, C)
        
        output = mlp(x)
        
        assert output.shape == (B, T, C), f"Expected shape {(B, T, C)}, got {output.shape}"
    
    def test_block_shapes(self, config, batch_config):
        """Test transformer block forward pass shapes."""
        block = Block(
            n_embd=config['n_embd'],
            n_head=config['n_head'],
            dropout=config['dropout'],
            block_size=config['block_size']
        )
        
        B, T, C = batch_config['batch_size'], batch_config['seq_len'], config['n_embd']
        x = torch.randn(B, T, C)
        
        output = block(x)
        
        assert output.shape == (B, T, C), f"Expected shape {(B, T, C)}, got {output.shape}"
    
    def test_transformer_forward_shapes(self, config, batch_config):
        """Test full transformer forward pass shapes."""
        model = TinyTransformer(**config)
        
        B, T = batch_config['batch_size'], batch_config['seq_len']
        V = config['vocab_size']
        
        # Test forward pass without targets
        idx = torch.randint(0, V, (B, T))
        logits, loss = model(idx)
        
        assert logits.shape == (B, T, V), f"Expected logits shape {(B, T, V)}, got {logits.shape}"
        assert loss is None, "Loss should be None when no targets provided"
        
        # Test forward pass with targets
        targets = torch.randint(0, V, (B, T))
        logits, loss = model(idx, targets)
        
        assert logits.shape == (B, T, V), f"Expected logits shape {(B, T, V)}, got {logits.shape}"
        assert isinstance(loss, torch.Tensor), "Loss should be a tensor when targets provided"
        assert loss.shape == (), f"Loss should be scalar, got shape {loss.shape}"
    
    def test_transformer_generation_shapes(self, config, batch_config):
        """Test generation output shapes."""
        model = TinyTransformer(**config)
        model.eval()
        
        B = batch_config['batch_size']
        start_len = 10
        max_new_tokens = 20
        
        start_idx = torch.randint(0, config['vocab_size'], (B, start_len))
        
        with torch.no_grad():
            generated = model.generate(start_idx, max_new_tokens=max_new_tokens)
        
        expected_len = start_len + max_new_tokens
        assert generated.shape == (B, expected_len), \
            f"Expected generation shape {(B, expected_len)}, got {generated.shape}"
    
    def test_different_sequence_lengths(self, config):
        """Test model with different sequence lengths."""
        model = TinyTransformer(**config)
        
        batch_size = 4
        vocab_size = config['vocab_size']
        
        # Test with various sequence lengths
        for seq_len in [1, 16, 32, 64]:  # Don't exceed block_size
            idx = torch.randint(0, vocab_size, (batch_size, seq_len))
            logits, _ = model(idx)
            
            assert logits.shape == (batch_size, seq_len, vocab_size), \
                f"Failed for seq_len={seq_len}: expected {(batch_size, seq_len, vocab_size)}, got {logits.shape}"
    
    def test_single_token_processing(self, config):
        """Test model with single tokens."""
        model = TinyTransformer(**config)
        
        # Single token, single batch
        idx = torch.randint(0, config['vocab_size'], (1, 1))
        logits, _ = model(idx)
        
        assert logits.shape == (1, 1, config['vocab_size'])
        
        # Single token, multiple batch
        batch_size = 4
        idx = torch.randint(0, config['vocab_size'], (batch_size, 1))
        logits, _ = model(idx)
        
        assert logits.shape == (batch_size, 1, config['vocab_size'])
    
    def test_max_sequence_length(self, config):
        """Test model at maximum sequence length."""
        model = TinyTransformer(**config)
        
        batch_size = 2
        seq_len = config['block_size']  # Maximum allowed length
        
        idx = torch.randint(0, config['vocab_size'], (batch_size, seq_len))
        logits, _ = model(idx)
        
        assert logits.shape == (batch_size, seq_len, config['vocab_size'])
    
    def test_sequence_length_exceeds_block_size(self, config):
        """Test that model raises error when sequence exceeds block_size."""
        model = TinyTransformer(**config)
        
        batch_size = 2
        seq_len = config['block_size'] + 1  # Exceeds maximum
        
        idx = torch.randint(0, config['vocab_size'], (batch_size, seq_len))
        
        with pytest.raises(AssertionError, match="exceeds block size"):
            model(idx)


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v"])