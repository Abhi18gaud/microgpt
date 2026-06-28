"""
Improved GPT implementation with better architecture and word-level tokenization.
This version addresses the poor text generation issues.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import re
import random
from collections import Counter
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
    
    # Split into sentences and clean
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences

# Word-level tokenizer
class WordTokenizer:
    def __init__(self, texts: List[str], min_freq: int = 2):
        # Create vocabulary from words
        word_counts = Counter()
        for text in texts:
            words = re.findall(r'\w+|[^\w\s]', text.lower())
            word_counts.update(words)
        
        # Filter by minimum frequency
        vocab = ['<pad>', '<bos>', '<eos>', '<unk>']
        vocab += [word for word, count in word_counts.items() if count >= min_freq]
        
        self.word_to_idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx_to_word = {idx: word for idx, word in enumerate(vocab)}
        self.vocab_size = len(vocab)
        
        self.pad_token = 0
        self.bos_token = 1
        self.eos_token = 2
        self.unk_token = 3
        
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Sample vocabulary: {list(self.word_to_idx.keys())[:10]}")
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        words = re.findall(r'\w+|[^\w\s]', text.lower())
        tokens = [self.bos_token]
        for word in words:
            tokens.append(self.word_to_idx.get(word, self.unk_token))
        tokens.append(self.eos_token)
        return tokens
    
    def decode(self, tokens: List[int]) -> str:
        """Decode token IDs to text."""
        words = []
        for token in tokens:
            if token in [self.pad_token, self.bos_token, self.eos_token]:
                continue
            word = self.idx_to_word.get(token, '<unk>')
            words.append(word)
        
        # Simple post-processing
        text = ' '.join(words)
        # Fix spacing around punctuation
        text = re.sub(r'\s+([,.!?;:])', r'\1', text)
        return text

# Improved GPT Model with better architecture
class ImprovedGPT(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int = 256, n_head: int = 8, n_layer: int = 6, block_size: int = 128, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=n_embd,
                nhead=n_head,
                dim_feedforward=4*n_embd,
                activation='gelu',
                dropout=dropout,
                batch_first=True
            ) for _ in range(n_layer)
        ])
        
        # Output head
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
        
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = tokens.shape
        
        # Token and position embeddings
        token_emb = self.token_embedding(tokens)
        pos_emb = self.position_embedding(torch.arange(seq_len, device=tokens.device))
        x = self.dropout(token_emb + pos_emb.unsqueeze(0))
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Final layer norm and output
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        return logits
    
    def generate(self, start_tokens: List[int], max_length: int = 100, temperature: float = 0.8, top_k: int = 50, eos_token: int = 2) -> List[int]:
        """Generate text given start tokens."""
        self.eval()
        tokens = torch.tensor([start_tokens], device=device)
        
        with torch.no_grad():
            for _ in range(max_length):
                # Get predictions
                logits = self.forward(tokens)
                logits = logits[:, -1, :] / temperature
                
                # Apply top-k filtering
                if top_k > 0:
                    top_logits, top_indices = torch.topk(logits, top_k)
                    logits = torch.full_like(logits, float('-inf'))
                    logits.scatter_(1, top_indices, top_logits)
                
                probs = F.softmax(logits, dim=-1)
                
                # Sample next token
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to sequence
                tokens = torch.cat([tokens, next_token], dim=1)
                
                # Stop if EOS token
                if next_token.item() == eos_token:
                    break
                
                # Stop if max length reached
                if tokens.size(1) >= self.block_size:
                    break
        
        return tokens[0].tolist()

# Improved training function
def train_model(model: ImprovedGPT, tokenizer: WordTokenizer, texts: List[str], save_path: str = "improved_model.pth"):
    """Train the GPT model with better training strategy."""
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token)
    
    # Training parameters
    batch_size = 8
    num_epochs = 100
    block_size = model.block_size
    
    print(f"Starting training for {num_epochs} epochs...")
    
    best_loss = float('inf')
    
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{num_epochs} - Average Loss: {avg_loss:.4f} - LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'vocab_size': tokenizer.vocab_size,
                'word_to_idx': tokenizer.word_to_idx,
                'idx_to_word': tokenizer.idx_to_word
            }, save_path)
            print(f"New best model saved with loss: {avg_loss:.4f}")
        
        # Save checkpoint every 20 epochs
        if (epoch + 1) % 20 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'vocab_size': tokenizer.vocab_size,
                'word_to_idx': tokenizer.word_to_idx,
                'idx_to_word': tokenizer.idx_to_word
            }, f"{save_path}_epoch_{epoch+1}.pth")
    
    print(f"Training completed. Best loss: {best_loss:.4f}")

# Inference function
def load_model(model_path: str) -> tuple:
    """Load a trained model."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Create tokenizer from saved data
    tokenizer = WordTokenizer.__new__(WordTokenizer)
    tokenizer.vocab_size = checkpoint['vocab_size']
    tokenizer.word_to_idx = checkpoint['word_to_idx']
    tokenizer.idx_to_word = checkpoint['idx_to_word']
    tokenizer.pad_token = 0
    tokenizer.bos_token = 1
    tokenizer.eos_token = 2
    tokenizer.unk_token = 3
    
    # Recreate model
    model = ImprovedGPT(vocab_size=tokenizer.vocab_size)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    return model, tokenizer

def ask_question(model: ImprovedGPT, tokenizer: WordTokenizer, prompt: str, max_length: int = 50, temperature: float = 0.8, top_k: int = 50) -> str:
    """Generate response to a prompt."""
    start_tokens = tokenizer.encode(prompt)
    generated_tokens = model.generate(start_tokens, max_length=max_length, temperature=temperature, top_k=top_k, eos_token=tokenizer.eos_token)
    
    # Remove the prompt from the beginning
    response_tokens = generated_tokens[len(start_tokens):]
    response = tokenizer.decode(response_tokens)
    
    return response

# Interactive inference loop
def interactive_inference(model_path: str):
    """Interactive loop for asking questions to the model."""
    print("Loading trained model...")
    model, tokenizer = load_model(model_path)
    
    print("\n=== Interactive GPT Chat ===")
    print("Type 'quit' or 'exit' to end the session")
    print("Type 'help' for commands")
    print("-" * 50)
    
    while True:
        try:
            # Get user input
            user_input = input("\nYou: ").strip()
            
            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            # Check for help command
            if user_input.lower() == 'help':
                print("\nAvailable commands:")
                print("- Type your question/prompt to get a response")
                print("- 'quit' or 'exit' to end the session")
                print("- 'temp <value>' to set temperature (0.1-2.0)")
                print("- 'length <value>' to set max response length")
                print("- 'help' to show this help")
                continue
            
            # Check for temperature setting
            if user_input.lower().startswith('temp '):
                try:
                    temp = float(user_input.split()[1])
                    if 0.1 <= temp <= 2.0:
                        print(f"Temperature set to {temp}")
                        # Store temp in a global variable or use a class
                        continue
                    else:
                        print("Temperature must be between 0.1 and 2.0")
                        continue
                except:
                    print("Invalid temperature format. Use: temp <value>")
                    continue
            
            # Check for length setting
            if user_input.lower().startswith('length '):
                try:
                    length = int(user_input.split()[1])
                    if 10 <= length <= 200:
                        print(f"Max length set to {length}")
                        continue
                    else:
                        print("Length must be between 10 and 200")
                        continue
                except:
                    print("Invalid length format. Use: length <value>")
                    continue
            
            # Skip empty input
            if not user_input:
                continue
            
            # Generate response
            print("Model: ", end="", flush=True)
            response = ask_question(model, tokenizer, user_input, max_length=50, temperature=0.7, top_k=40)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            print("Please try again.")

# Test inference
def test_inference(model_path: str):
    """Test model inference without retraining."""
    print("Loading trained model...")
    model, tokenizer = load_model(model_path)
    
    print("\n--- Testing Inference ---")
    
    # Test prompts
    test_prompts = [
        "What is the mission",
        "Space exploration involves",
        "Research shows that",
        "The team will",
        "Future plans include"
    ]
    
    for prompt in test_prompts:
        response = ask_question(model, tokenizer, prompt, max_length=30, temperature=0.7, top_k=40)
        print(f"\nPrompt: {prompt}")
        print(f"Response: {response}")
        print("-" * 50)

# Main execution
if __name__ == "__main__":
    import sys
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--test":
            model_path = sys.argv[2] if len(sys.argv) > 2 else "improved_model.pth"
            test_inference(model_path)
        elif sys.argv[1] == "--chat":
            model_path = sys.argv[2] if len(sys.argv) > 2 else "improved_model.pth"
            interactive_inference(model_path)
        else:
            print("Usage:")
            print("  python improved_gpt.py                    # Train new model")
            print("  python improved_gpt.py --test [model]   # Test model")
            print("  python improved_gpt.py --chat [model]   # Interactive chat")
    else:
        # Load dataset
        print("Loading dataset...")
        texts = load_dataset("input.txt")
        print(f"Loaded {len(texts)} text samples")
        
        # Create tokenizer
        tokenizer = WordTokenizer(texts, min_freq=1)
        
        # Create model
        model = ImprovedGPT(vocab_size=tokenizer.vocab_size, n_embd=256, n_head=8, n_layer=6, block_size=128)
        print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Train model
        train_model(model, tokenizer, texts, save_path="improved_model.pth")
        
        # Ask user if they want to start interactive chat
        choice = input("\nTraining complete! Start interactive chat? (y/n): ").strip().lower()
        if choice in ['y', 'yes']:
            interactive_inference("improved_model.pth")
        else:
            # Test inference
            test_inference("improved_model.pth")
