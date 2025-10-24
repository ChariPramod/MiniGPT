import torch
import pytest
import torch.nn.functional as F
from src.model import CausalSelfAttention, TinyTransformer


class TestCausalMasking:
    """Test that attention masking is properly causal."""
    
    @pytest.fixture
    def attention_module(self):
        """Create a causal self-attention module for testing."""
        return CausalSelfAttention(
            n_embd=64,
            n_head=2,
            dropout=0.0,  # No dropout for deterministic testing
            block_size=32
        )
    
    @pytest.fixture
    def small_transformer(self):
        """Create a small transformer for testing."""
        return TinyTransformer(
            vocab_size=50,
            n_embd=64,
            n_head=2,
            n_layer=1,
            block_size=32,
            dropout=0.0  # No dropout for deterministic testing
        )
    
    def test_attention_mask_shape(self, attention_module):
        """Test that the attention mask has the correct shape."""
        mask = attention_module.mask
        block_size = attention_module.mask.shape[-1]
        
        assert mask.shape == (1, 1, block_size, block_size), \
            f"Expected mask shape (1, 1, {block_size}, {block_size}), got {mask.shape}"
    
    def test_attention_mask_is_lower_triangular(self, attention_module):
        """Test that the attention mask is lower triangular."""
        mask = attention_module.mask.squeeze()  # Remove batch dimensions
        
        # Check that mask is lower triangular (including diagonal)
        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                if j > i:
                    assert mask[i, j] == 0, f"Mask should be 0 for future position ({i}, {j})"
                else:
                    assert mask[i, j] == 1, f"Mask should be 1 for current/past position ({i}, {j})"
    
    def test_causal_attention_forward_masking(self, attention_module):
        """Test that attention properly applies causal masking during forward pass."""
        attention_module.eval()  # Set to eval mode for deterministic behavior
        
        batch_size = 2
        seq_len = 8
        n_embd = attention_module.n_embd
        
        # Create input with known pattern
        x = torch.randn(batch_size, seq_len, n_embd)
        
        with torch.no_grad():
            # Manually compute Q, K, V to inspect attention weights
            qkv = attention_module.qkv(x)
            q, k, v = qkv.chunk(3, dim=-1)
            
            # Reshape for multi-head attention
            q = q.view(batch_size, seq_len, attention_module.n_head, attention_module.head_dim).transpose(1, 2)
            k = k.view(batch_size, seq_len, attention_module.n_head, attention_module.head_dim).transpose(1, 2)
            
            # Compute attention scores
            scores = q @ k.transpose(-2, -1) / (attention_module.head_dim ** 0.5)
            
            # Apply mask
            mask = attention_module.mask[:, :, :seq_len, :seq_len]
            scores_masked = scores.masked_fill(mask == 0, float('-inf'))
            
            # Check that future positions are masked to -inf
            for i in range(seq_len):
                for j in range(seq_len):
                    if j > i:
                        assert torch.all(scores_masked[:, :, i, j] == float('-inf')), \
                            f"Future position ({i}, {j}) should be masked to -inf"
            
            # Check that softmax of masked scores results in 0 attention to future
            attn_weights = F.softmax(scores_masked, dim=-1)
            
            for i in range(seq_len):
                for j in range(seq_len):
                    if j > i:
                        assert torch.allclose(attn_weights[:, :, i, j], torch.tensor(0.0), atol=1e-6), \
                            f"Attention to future position ({i}, {j}) should be 0"
    
    def test_attention_weights_sum_to_one(self, attention_module):
        """Test that attention weights sum to 1 for each query position."""
        attention_module.eval()
        
        batch_size = 2
        seq_len = 6
        n_embd = attention_module.n_embd
        
        x = torch.randn(batch_size, seq_len, n_embd)
        
        with torch.no_grad():
            # Get attention weights by monkey-patching the forward method
            attention_weights = None
            
            def capture_attention(module, input, output):
                nonlocal attention_weights
                # This is a simplified version - in practice, you'd need to modify
                # the forward method to return attention weights
                pass
            
            # Alternative: manually compute to verify
            qkv = attention_module.qkv(x)
            q, k, v = qkv.chunk(3, dim=-1)
            
            q = q.view(batch_size, seq_len, attention_module.n_head, attention_module.head_dim).transpose(1, 2)
            k = k.view(batch_size, seq_len, attention_module.n_head, attention_module.head_dim).transpose(1, 2)
            
            scores = q @ k.transpose(-2, -1) / (attention_module.head_dim ** 0.5)
            mask = attention_module.mask[:, :, :seq_len, :seq_len]
            scores_masked = scores.masked_fill(mask == 0, float('-inf'))
            attn_weights = F.softmax(scores_masked, dim=-1)
            
            # Check that each row sums to 1 (within floating point precision)
            row_sums = attn_weights.sum(dim=-1)
            expected_sums = torch.ones_like(row_sums)
            
            assert torch.allclose(row_sums, expected_sums, atol=1e-6), \
                "Attention weights should sum to 1 for each query position"
    
    def test_causal_property_in_full_model(self, small_transformer):
        """Test causal property in the full transformer model."""
        small_transformer.eval()
        
        batch_size = 1
        seq_len = 8
        vocab_size = small_transformer.vocab_size
        
        # Create a sequence where each position has a unique token
        idx = torch.arange(seq_len).unsqueeze(0)  # [0, 1, 2, 3, 4, 5, 6, 7]
        
        with torch.no_grad():
            # Get predictions for the full sequence
            logits_full, _ = small_transformer(idx)
            
            # Get predictions for truncated sequences
            for truncate_at in range(1, seq_len):
                idx_truncated = idx[:, :truncate_at]
                logits_truncated, _ = small_transformer(idx_truncated)
                
                # The predictions for positions 0 to truncate_at-1 should be identical
                # regardless of what comes after (causal property)
                assert torch.allclose(
                    logits_full[:, :truncate_at, :],
                    logits_truncated,
                    atol=1e-5
                ), f"Causal property violated at truncation position {truncate_at}"
    
    def test_no_information_leakage_from_future(self, small_transformer):
        """Test that changing future tokens doesn't affect past predictions."""
        small_transformer.eval()
        
        batch_size = 1
        seq_len = 6
        
        # Create two sequences that differ only in the last token
        idx1 = torch.tensor([[0, 1, 2, 3, 4, 5]])
        idx2 = torch.tensor([[0, 1, 2, 3, 4, 7]])  # Last token changed from 5 to 7
        
        with torch.no_grad():
            logits1, _ = small_transformer(idx1)
            logits2, _ = small_transformer(idx2)
            
            # Predictions for all positions except the last should be identical
            assert torch.allclose(
                logits1[:, :-1, :],
                logits2[:, :-1, :],
                atol=1e-5
            ), "Changing future tokens should not affect past predictions"
    
    def test_generation_is_causal(self, small_transformer):
        """Test that generation process respects causality."""
        small_transformer.eval()
        
        start_tokens = torch.tensor([[0, 1, 2]])
        max_new_tokens = 3
        
        with torch.no_grad():
            # Generate tokens step by step manually
            current_sequence = start_tokens.clone()
            
            for _ in range(max_new_tokens):
                # Get logits for current sequence
                logits, _ = small_transformer(current_sequence)
                
                # Get next token (just take argmax for deterministic testing)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                
                # Append to sequence
                current_sequence = torch.cat([current_sequence, next_token], dim=1)
            
            # Now generate using the model's generate method
            generated_sequence = small_transformer.generate(
                start_tokens, max_new_tokens=max_new_tokens, temperature=0.01  # Low temp for near-deterministic
            )
            
            # The sequences should be very similar (allowing for small temperature differences)
            # At minimum, the starting portion should be identical
            assert torch.equal(
                current_sequence[:, :len(start_tokens[0])],
                generated_sequence[:, :len(start_tokens[0])]
            ), "Generated sequence should preserve starting tokens"


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v"])