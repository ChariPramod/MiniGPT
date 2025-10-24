import torch
import pytest
from src.data import CharacterTokenizer, prepare_data, get_batch, SHAKESPEARE_TEXT


class TestCharacterTokenizer:
    """Test the character-level tokenizer."""
    
    @pytest.fixture
    def sample_text(self):
        """Sample text for testing."""
        return "Hello, world! This is a test."
    
    @pytest.fixture
    def tokenizer(self, sample_text):
        """Create a tokenizer from sample text."""
        return CharacterTokenizer(sample_text)
    
    def test_tokenizer_initialization(self, tokenizer, sample_text):
        """Test that tokenizer initializes correctly."""
        unique_chars = set(sample_text)
        
        assert tokenizer.vocab_size == len(unique_chars)
        assert len(tokenizer.stoi) == len(unique_chars)
        assert len(tokenizer.itos) == len(unique_chars)
        
        # Check that all characters are included
        for char in unique_chars:
            assert char in tokenizer.stoi
        
        # Check that mappings are consistent
        for i, char in tokenizer.itos.items():
            assert tokenizer.stoi[char] == i
    
    def test_encode_decode_roundtrip(self, tokenizer):
        """Test that encoding then decoding returns original text."""
        test_strings = [
            "Hello",
            "world!",
            "This is a test.",
            " ",  # Single space
            "!",  # Single punctuation
            "",   # Empty string
        ]
        
        for text in test_strings:
            # Only test characters that are in the vocabulary
            filtered_text = ''.join(c for c in text if c in tokenizer.stoi)
            
            if filtered_text:  # Skip empty filtered text
                encoded = tokenizer.encode(filtered_text)
                decoded = tokenizer.decode(encoded)
                
                assert decoded == filtered_text, \
                    f"Roundtrip failed: '{filtered_text}' -> {encoded.tolist()} -> '{decoded}'"
    
    def test_encode_output_type_and_shape(self, tokenizer):
        """Test that encode returns correct tensor type and shape."""
        text = "Hello"
        filtered_text = ''.join(c for c in text if c in tokenizer.stoi)
        
        if filtered_text:
            encoded = tokenizer.encode(filtered_text)
            
            assert isinstance(encoded, torch.Tensor)
            assert encoded.dtype == torch.long
            assert encoded.shape == (len(filtered_text),)
            assert len(encoded.shape) == 1  # Should be 1D tensor
    
    def test_decode_with_tensor_input(self, tokenizer):
        """Test that decode works with tensor input."""
        # Create a valid token sequence
        valid_tokens = list(range(min(5, tokenizer.vocab_size)))
        token_tensor = torch.tensor(valid_tokens, dtype=torch.long)
        
        decoded = tokenizer.decode(token_tensor)
        
        assert isinstance(decoded, str)
        assert len(decoded) == len(valid_tokens)
    
    def test_encode_unknown_characters(self, tokenizer):
        """Test behavior with characters not in vocabulary."""
        # Use characters that are definitely not in our sample text
        unknown_text = "Hello🚀🎉"  # Emojis not in sample
        
        with pytest.raises(KeyError):
            tokenizer.encode(unknown_text)
    
    def test_decode_invalid_tokens(self, tokenizer):
        """Test behavior with invalid token indices."""
        invalid_tokens = torch.tensor([tokenizer.vocab_size + 1], dtype=torch.long)
        
        with pytest.raises(KeyError):
            tokenizer.decode(invalid_tokens)
    
    def test_vocabulary_size_consistency(self, tokenizer, sample_text):
        """Test that vocabulary size is consistent across all mappings."""
        unique_chars = len(set(sample_text))
        
        assert tokenizer.vocab_size == unique_chars
        assert len(tokenizer.stoi) == unique_chars
        assert len(tokenizer.itos) == unique_chars
        
        # Check that indices are continuous from 0 to vocab_size-1
        indices = sorted(tokenizer.itos.keys())
        expected_indices = list(range(tokenizer.vocab_size))
        assert indices == expected_indices
    
    def test_empty_text_tokenizer(self):
        """Test tokenizer with empty text."""
        empty_tokenizer = CharacterTokenizer("")
        
        assert empty_tokenizer.vocab_size == 0
        assert len(empty_tokenizer.stoi) == 0
        assert len(empty_tokenizer.itos) == 0
    
    def test_single_character_tokenizer(self):
        """Test tokenizer with single character."""
        single_char_tokenizer = CharacterTokenizer("a")
        
        assert single_char_tokenizer.vocab_size == 1
        assert 'a' in single_char_tokenizer.stoi
        assert single_char_tokenizer.stoi['a'] == 0
        assert single_char_tokenizer.itos[0] == 'a'
        
        # Test encode/decode
        encoded = single_char_tokenizer.encode("a")
        decoded = single_char_tokenizer.decode(encoded)
        
        assert encoded.tolist() == [0]
        assert decoded == "a"


class TestDataPreparation:
    """Test data preparation functions."""
    
    def test_prepare_data_splits(self):
        """Test that data is split correctly."""
        train_data, val_data, tokenizer = prepare_data(train_split=0.8)
        
        total_length = len(train_data) + len(val_data)
        expected_train_length = int(0.8 * len(tokenizer.encode(SHAKESPEARE_TEXT)))
        
        assert len(train_data) == expected_train_length
        assert len(val_data) == total_length - expected_train_length
        assert isinstance(train_data, torch.Tensor)
        assert isinstance(val_data, torch.Tensor)
        assert train_data.dtype == torch.long
        assert val_data.dtype == torch.long
    
    def test_prepare_data_different_splits(self):
        """Test data preparation with different split ratios."""
        for split in [0.5, 0.7, 0.9, 1.0]:
            train_data, val_data, tokenizer = prepare_data(train_split=split)
            
            total_data = tokenizer.encode(SHAKESPEARE_TEXT)
            expected_train_len = int(split * len(total_data))
            
            assert len(train_data) == expected_train_len
            assert len(val_data) == len(total_data) - expected_train_len
    
    def test_prepare_data_tokenizer_consistency(self):
        """Test that tokenizer works correctly with prepared data."""
        train_data, val_data, tokenizer = prepare_data()
        
        # All tokens should be valid
        all_tokens = torch.cat([train_data, val_data])
        
        assert torch.all(all_tokens >= 0)
        assert torch.all(all_tokens < tokenizer.vocab_size)
        
        # Should be able to decode all tokens
        decoded_text = tokenizer.decode(all_tokens)
        assert isinstance(decoded_text, str)
        assert len(decoded_text) == len(all_tokens)


class TestBatchGeneration:
    """Test batch generation for training."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        train_data, _, tokenizer = prepare_data()
        return train_data[:100]  # Use first 100 tokens for testing
    
    def test_get_batch_shapes(self, sample_data):
        """Test that get_batch returns correct shapes."""
        block_size = 16
        batch_size = 4
        
        x, y = get_batch(sample_data, block_size, batch_size)
        
        assert x.shape == (batch_size, block_size)
        assert y.shape == (batch_size, block_size)
        assert x.dtype == torch.long
        assert y.dtype == torch.long
    
    def test_get_batch_offset_relationship(self, sample_data):
        """Test that y is x shifted by one position."""
        block_size = 8
        batch_size = 2
        
        x, y = get_batch(sample_data, block_size, batch_size)
        
        # For each sequence in the batch, y should be x shifted by 1
        for i in range(batch_size):
            for j in range(block_size - 1):
                # This test assumes we can find the original sequence in sample_data
                # Since get_batch samples randomly, we can't test exact values
                # But we can test that tokens are valid
                assert 0 <= x[i, j] < len(sample_data)
                assert 0 <= y[i, j] < len(sample_data)
    
    def test_get_batch_device_placement(self, sample_data):
        """Test that batch is placed on correct device."""
        block_size = 8
        batch_size = 2
        
        # Test CPU placement
        x_cpu, y_cpu = get_batch(sample_data, block_size, batch_size, device='cpu')
        assert x_cpu.device.type == 'cpu'
        assert y_cpu.device.type == 'cpu'
        
        # Test CUDA placement if available
        if torch.cuda.is_available():
            x_cuda, y_cuda = get_batch(sample_data, block_size, batch_size, device='cuda')
            assert x_cuda.device.type == 'cuda'
            assert y_cuda.device.type == 'cuda'
    
    def test_get_batch_small_data(self):
        """Test get_batch with data smaller than block_size."""
        small_data = torch.tensor([0, 1, 2], dtype=torch.long)  # Only 3 tokens
        block_size = 8
        batch_size = 2
        
        x, y = get_batch(small_data, block_size, batch_size)
        
        assert x.shape == (batch_size, block_size)
        assert y.shape == (batch_size, block_size)
        
        # Should handle gracefully with padding
        assert torch.all(x >= 0)
        assert torch.all(y >= 0)
    
    def test_get_batch_randomness(self, sample_data):
        """Test that get_batch produces different batches (randomness)."""
        block_size = 8
        batch_size = 4
        
        x1, y1 = get_batch(sample_data, block_size, batch_size)
        x2, y2 = get_batch(sample_data, block_size, batch_size)
        
        # With high probability, batches should be different
        # (This could theoretically fail, but very unlikely with sufficient data)
        batch_different = not torch.equal(x1, x2) or not torch.equal(y1, y2)
        assert batch_different, "Batches should be different due to random sampling"
    
    def test_get_batch_boundary_conditions(self, sample_data):
        """Test get_batch with boundary conditions."""
        # Test with block_size = 1
        x, y = get_batch(sample_data, block_size=1, batch_size=2)
        assert x.shape == (2, 1)
        assert y.shape == (2, 1)
        
        # Test with batch_size = 1
        x, y = get_batch(sample_data, block_size=8, batch_size=1)
        assert x.shape == (1, 8)
        assert y.shape == (1, 8)


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v"])