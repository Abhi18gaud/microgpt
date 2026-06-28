"""
PyTorch-based GPT implementation with GPU support and model saving.
This version fixes the issues with the original pure Python implementation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import random
import json
from typing import List, Dict, Any

# Set random seed for reproducibility
torch.manual_seed(42)
random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load and prepare dataset
def load_dataset(file_path: str) -> List[str]:
    """Load text data from file and prepare for training."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file {file_path} not found")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Split into lines and filter empty ones
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    return lines

# Tokenizer
class SimpleTokenizer:
    def __init__(self, texts: List[str]):
        # Create vocabulary from all unique characters
        all_text = ''.join(texts)
        self.chars = sorted(list(set(all_text)))
        self.vocab_size = len(self.chars) + 2  # +2 for special tokens
        
        # Create mappings
        self.char_to_idx = {ch: i+2 for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i+2: ch for i, ch in enumerate(self.chars)}
        
        # Special tokens
        self.pad_token = 0
        self.bos_token = 1
        self.eos_token = self.vocab_size - 1
        
        # Add special tokens to mappings
        self.char_to_idx['<pad>'] = self.pad_token
        self.char_to_idx['<bos>'] = self.bos_token
        self.char_to_idx['<eos>'] = self.eos_token
        self.idx_to_char[self.pad_token] = '<pad>'
        self.idx_to_char[self.bos_token] = '<bos>'
        self.idx_to_char[self.eos_token] = '<eos>'
        
        print(f"Vocabulary size: {self.vocab_size}")
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        return [self.bos_token] + [self.char_to_idx.get(ch, self.char_to_idx[' ']) for ch in text] + [self.eos_token]
    
    def decode(self, tokens: List[int]) -> str:
        """Decode token IDs to text."""
        return ''.join([self.idx_to_char.get(token, '<unk>') for token in tokens if token not in [self.pad_token, self.bos_token, self.eos_token]])

# GPT Model
class GPT(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int = 128, n_head: int = 4, n_layer: int = 4, block_size: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.head_dim = n_embd // n_head
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=n_embd,
                nhead=n_head,
                dim_feedforward=4*n_embd,
                activation='relu',
                batch_first=True
            ) for _ in range(n_layer)
        ])
        
        # Output head
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = tokens.shape
        
        # Token and position embeddings
        token_emb = self.token_embedding(tokens)
        pos_emb = self.position_embedding(torch.arange(seq_len, device=tokens.device))
        x = token_emb + pos_emb.unsqueeze(0)
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Final layer norm and output
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        return logits
    
    def generate(self, start_tokens: List[int], max_length: int = 100, temperature: float = 0.8) -> List[int]:
        """Generate text given start tokens."""
        self.eval()
        tokens = torch.tensor([start_tokens], device=device)
        
        with torch.no_grad():
            for _ in range(max_length):
                # Get predictions
                logits = self.forward(tokens)
                logits = logits[:, -1, :] / temperature
                probs = F.softmax(logits, dim=-1)
                
                # Sample next token
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to sequence
                tokens = torch.cat([tokens, next_token], dim=1)
                
                # Stop if EOS token
                if next_token.item() == 1:  # BOS token (we're using it as EOS)
                    break
        
        return tokens[0].tolist()

# Training function
def train_model(model: GPT, tokenizer: SimpleTokenizer, texts: List[str], save_path: str = "model.pth"):
    """Train the GPT model."""
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token)
    
    # Training parameters
    batch_size = 16
    num_epochs = 50
    block_size = model.block_size
    
    print(f"Starting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        
        # Shuffle texts
        random.shuffle(texts)
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Prepare batch
            batch_tokens = []
            for text in batch_texts:
                tokens = tokenizer.encode(text)
                # Pad or truncate to block_size
                if len(tokens) > block_size:
                    tokens = tokens[:block_size]
                else:
                    tokens = tokens + [tokenizer.pad_token] * (block_size - len(tokens))
                batch_tokens.append(tokens)
            
            # Convert to tensors
            input_ids = torch.tensor(batch_tokens, device=device)
            
            # Prepare targets (shifted by 1)
            targets = torch.roll(input_ids, -1, dims=1)
            targets[:, -1] = tokenizer.pad_token
            
            # Forward pass
            optimizer.zero_grad()
            logits = model(input_ids)
            
            # Calculate loss
            loss = criterion(logits.view(-1, model.vocab_size), targets.view(-1))
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs} - Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'vocab_size': tokenizer.vocab_size,
                'char_to_idx': tokenizer.char_to_idx,
                'idx_to_char': tokenizer.idx_to_char
            }, f"{save_path}_epoch_{epoch+1}.pth")
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'vocab_size': tokenizer.vocab_size,
        'char_to_idx': tokenizer.char_to_idx,
        'idx_to_char': tokenizer.idx_to_char
    }, save_path)
    
    print(f"Model saved to {save_path}")

# Inference function
def load_model(model_path: str) -> tuple:
    """Load a trained model."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Create tokenizer from saved data
    tokenizer = SimpleTokenizer.__new__(SimpleTokenizer)  # Create without calling __init__
    tokenizer.vocab_size = checkpoint['vocab_size']
    tokenizer.char_to_idx = checkpoint['char_to_idx']
    tokenizer.idx_to_char = checkpoint['idx_to_char']
    tokenizer.pad_token = 0
    tokenizer.bos_token = 1
    tokenizer.eos_token = tokenizer.vocab_size - 1
    
    # Recreate model
    model = GPT(vocab_size=tokenizer.vocab_size)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    return model, tokenizer

def ask_question(model: GPT, tokenizer: SimpleTokenizer, prompt: str, max_length: int = 200, temperature: float = 0.8) -> str:
    """Generate response to a prompt."""
    start_tokens = tokenizer.encode(prompt)
    generated_tokens = model.generate(start_tokens, max_length=max_length, temperature=temperature)
    
    # Remove the prompt from the beginning
    response_tokens = generated_tokens[len(start_tokens):]
    response = tokenizer.decode(response_tokens)
    
    return response

# Simple inference function for testing
def test_inference(model_path: str):
    """Test model inference without retraining."""
    print("Loading trained model...")
    model, tokenizer = load_model(model_path)
    
    print("\n--- Testing Inference ---")
    
    # Test prompts
    test_prompts = [
        "What is",
        "The mission", 
        "Space exploration",
        "Research shows"
    ]
    
    for prompt in test_prompts:
        response = ask_question(model, tokenizer, prompt, max_length=100, temperature=0.8)
        print(f"\nPrompt: {prompt}")
        print(f"Response: {response}")
        print("-" * 50)

# Main execution
if __name__ == "__main__":
    import sys
    
    # Check if we want to test existing model
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        model_path = sys.argv[2] if len(sys.argv) > 2 else "trained_model.pth"
        test_inference(model_path)
    else:
        # Load dataset
        print("Loading dataset...")
        texts = load_dataset("input.txt")
        print(f"Loaded {len(texts)} text samples")
        
        # Create tokenizer
        tokenizer = SimpleTokenizer(texts)
        
        # Create model
        model = GPT(vocab_size=tokenizer.vocab_size, n_embd=128, n_head=4, n_layer=4, block_size=128)
        print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Train model
        train_model(model, tokenizer, texts, save_path="trained_model.pth")
        
        # Test inference
        print("\n--- Testing Inference ---")
        
        # Load the trained model
        loaded_model, loaded_tokenizer = load_model("trained_model.pth")
        
        # Test prompts
        test_prompts = [
            "What is",
            "The mission",
            "Space exploration",
            "Research shows"
        ]
        
        for prompt in test_prompts:
            response = ask_question(loaded_model, loaded_tokenizer, prompt, max_length=100, temperature=0.8)
            print(f"\nPrompt: {prompt}")
            print(f"Response: {response}")
            print("-" * 50)
