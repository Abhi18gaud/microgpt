"""
Advanced GPT Implementation with Professional Chat Interface
Configuration-driven system with ChatGPT/Gemini-like experience
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import re
import random
import json
import time
from collections import Counter
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import argparse

# ============================================================================
# CONFIGURATION - Edit all settings here
# ============================================================================

@dataclass
class ModelConfig:
    """Model architecture configuration"""
    n_embd: int = 128           # Further reduced for CPU stability
    n_head: int = 4             # Reduced attention heads
    n_layer: int = 2             # Fewer layers for CPU
    block_size: int = 64          # Smaller sequence length
    dropout: float = 0.1         # Dropout rate
    vocab_min_freq: int = 1      # Minimum word frequency for vocabulary

@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    batch_size: int = 4          # Reduced batch size for stability
    num_epochs: int = 50         # Reduced epochs
    learning_rate: float = 5e-4   # Higher learning rate
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    save_every: int = 10        # Save checkpoint every N epochs
    eval_every: int = 5          # Evaluate every N epochs

@dataclass
class GenerationConfig:
    """Text generation parameters"""
    temperature: float = 0.1     # Sampling temperature (0.1-2.0)
    top_k: int = 50             # Top-k sampling
    top_p: float = 0.9          # Nucleus sampling
    max_length: int = 100        # Maximum response length
    repetition_penalty: float = 1.1  # Prevent repetition

@dataclass
class ChatConfig:
    """Chat interface settings"""
    model_name: str = "USSRO-Assistant"
    system_prompt: str = """You are USSRO Assistant, an AI helper for the Universe Space Science Research Organisation. 
You are knowledgeable about space exploration, satellite technology, astrophysics, and USSRO's missions and services.
Provide helpful, accurate, and engaging responses about space science and technology."""
    
    welcome_message: str = """🚀 Welcome to USSRO Assistant!
I'm here to help you with information about space exploration, satellite technology, 
USSRO missions, and any space science questions you may have.

Type 'help' for commands or start asking questions right away!"""
    
    typing_delay: float = 0.02   # Simulate typing (seconds per character)
    show_thinking: bool = True    # Show "Thinking..." indicator

@dataclass
class SystemConfig:
    """System-wide settings"""
    device: str = "gpu"           # Force CPU to avoid CUDA issues
    model_path: str = "advanced_model.pth"
    data_path: str = "input.txt"
    random_seed: int = 42
    log_level: str = "INFO"

# Global configuration instances
MODEL_CONFIG = ModelConfig()
TRAINING_CONFIG = TrainingConfig()
GENERATION_CONFIG = GenerationConfig()
CHAT_CONFIG = ChatConfig()
SYSTEM_CONFIG = SystemConfig()

# ============================================================================
# CORE IMPLEMENTATION
# ============================================================================

# Set random seeds
torch.manual_seed(SYSTEM_CONFIG.random_seed)
random.seed(SYSTEM_CONFIG.random_seed)

# Device configuration
def get_device():
    if SYSTEM_CONFIG.device == "gpu":
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(SYSTEM_CONFIG.device)

device = get_device()
print(f"🔧 Using device: {device}")

# Enhanced tokenizer with better vocabulary handling
class AdvancedTokenizer:
    def __init__(self, texts: List[str], config: ModelConfig = MODEL_CONFIG):
        self.config = config
        
        # Build vocabulary with better filtering
        word_counts = Counter()
        for text in texts:
            words = re.findall(r'\w+|[^\w\s]', text.lower())
            word_counts.update(words)
        
        # Create vocabulary with most common words only
        self.vocab = ['<pad>', '<bos>', '<eos>', '<unk>']
        
        # Add most common words (limit vocabulary size for stability)
        common_words = [word for word, count in word_counts.most_common(500)]
        for word in common_words:
            self.vocab.append(word)
        
        self.word_to_idx = {word: idx for idx, word in enumerate(self.vocab)}
        self.idx_to_word = {idx: word for idx, word in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)
        
        # Special tokens
        self.pad_token = 0
        self.bos_token = 1
        self.eos_token = 2
        self.unk_token = 3
        
        print(f"📚 Vocabulary size: {self.vocab_size}")
        print(f"🔤 Sample vocab: {self.vocab[:10]}")
        print(f"📊 Most common words: {common_words[:10]}")
    
    def encode(self, text: str) -> List[int]:
        """Simplified encoding without complex subword logic"""
        words = re.findall(r'\w+|[^\w\s]', text.lower())
        tokens = [self.bos_token]
        
        for word in words:
            if word in self.word_to_idx:
                tokens.append(self.word_to_idx[word])
            else:
                tokens.append(self.unk_token)
        
        tokens.append(self.eos_token)
        return tokens
    
    def decode(self, tokens: List[int]) -> str:
        """Simplified decoding"""
        words = []
        for token in tokens:
            if token in [self.pad_token, self.bos_token, self.eos_token]:
                continue
            
            word = self.idx_to_word.get(token, '<unk>')
            if word != '<unk>':
                words.append(word)
        
        # Post-processing
        text = ' '.join(words)
        text = re.sub(r'\s+([,.!?;:])', r'\1', text)
        text = re.sub(r'(\w+)\s+([,.!?;:])', r'\1\2', text)
        
        return text

# Advanced GPT model with improvements
class AdvancedGPT(nn.Module):
    def __init__(self, vocab_size: int, config: ModelConfig = MODEL_CONFIG):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        
        # Embeddings with positional encoding
        self.token_embedding = nn.Embedding(vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        
        # Transformer layers with improved architecture
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.n_embd,
                nhead=config.n_head,
                dim_feedforward=4*config.n_embd,
                activation='gelu',
                dropout=config.dropout,
                batch_first=True,
                norm_first=True  # Pre-norm for better stability
            ) for _ in range(config.n_layer)
        ])
        
        # Output head with layer normalization
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, vocab_size, bias=False)
        
        # Tie embeddings
        self.lm_head.weight = self.token_embedding.weight
        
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
        
        # Embeddings
        token_emb = self.token_embedding(tokens)
        pos_emb = self.position_embedding(torch.arange(seq_len, device=tokens.device))
        x = self.dropout(token_emb + pos_emb.unsqueeze(0))
        
        # Transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Output
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        return logits
    
    def generate(self, start_tokens: List[int], config: GenerationConfig = GENERATION_CONFIG) -> List[int]:
        """Advanced generation with multiple sampling strategies"""
        self.eval()
        tokens = torch.tensor([start_tokens], device=device)
        
        with torch.no_grad():
            for _ in range(config.max_length):
                # Get predictions
                logits = self.forward(tokens)
                logits = logits[:, -1, :] / config.temperature
                
                # Apply repetition penalty
                for token in set(tokens[0].tolist()):
                    logits[0, token] /= config.repetition_penalty
                
                # Top-k filtering
                if config.top_k > 0:
                    top_logits, top_indices = torch.topk(logits, config.top_k)
                    logits = torch.full_like(logits, float('-inf'))
                    logits.scatter_(1, top_indices, top_logits)
                
                # Nucleus (top-p) filtering
                if config.top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above the threshold
                    sorted_indices_to_remove = cumulative_probs > config.top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float('-inf')
                
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                tokens = torch.cat([tokens, next_token], dim=1)
                
                # Stop conditions
                if next_token.item() == 2:  # EOS token
                    break
                if tokens.size(1) >= self.config.block_size:
                    break
        
        return tokens[0].tolist()

# Enhanced training with learning rate scheduling
class AdvancedTrainer:
    def __init__(self, model: AdvancedGPT, tokenizer: AdvancedTokenizer, config: TrainingConfig = TRAINING_CONFIG):
        self.model = model.to(device)  # Ensure model is on the correct device
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        
        # Optimizer with weight decay
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=config.learning_rate, 
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=config.num_epochs//4, T_mult=2
        )
        
        self.criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token)
        self.best_loss = float('inf')
        
    def train_epoch(self, texts: List[str]) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        random.shuffle(texts)
        
        for i in range(0, len(texts), self.config.batch_size):
            batch_texts = texts[i:i+self.config.batch_size]
            
            # Prepare batch
            batch_tokens = []
            for text in batch_texts:
                tokens = self.tokenizer.encode(text)
                if len(tokens) > self.model.config.block_size:
                    tokens = tokens[:self.model.config.block_size]
                else:
                    tokens = tokens + [self.tokenizer.pad_token] * (self.model.config.block_size - len(tokens))
                batch_tokens.append(tokens)
            
            input_ids = torch.tensor(batch_tokens, device=self.device)
            targets = torch.roll(input_ids, -1, dims=1)
            targets[:, -1] = self.tokenizer.pad_token
            
            # Ensure targets are also on the same device
            targets = targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(input_ids)
            loss = self.criterion(logits.view(-1, self.model.vocab_size), targets.view(-1))
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def train(self, texts: List[str], save_path: str):
        """Full training loop"""
        print(f"🚀 Starting training for {self.config.num_epochs} epochs...")
        print(f"📊 Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.config.num_epochs):
            start_time = time.time()
            avg_loss = self.train_epoch(texts)
            epoch_time = time.time() - start_time
            
            # Learning rate scheduling
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            
            print(f"📈 Epoch {epoch+1:3d}/{self.config.num_epochs} | "
                  f"Loss: {avg_loss:.4f} | LR: {current_lr:.6f} | "
                  f"Time: {epoch_time:.1f}s")
            
            # Save best model
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint(save_path, epoch, avg_loss)
                print(f"💾 New best model saved! Loss: {avg_loss:.4f}")
            
            # Save periodic checkpoints
            if (epoch + 1) % self.config.save_every == 0:
                self.save_checkpoint(f"{save_path}_epoch_{epoch+1}", epoch, avg_loss)
        
        print(f"✅ Training completed! Best loss: {self.best_loss:.4f}")
    
    def save_checkpoint(self, path: str, epoch: int, loss: float):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'vocab_size': self.tokenizer.vocab_size,
            'word_to_idx': self.tokenizer.word_to_idx,
            'idx_to_word': self.tokenizer.idx_to_word,
            'model_config': asdict(self.model.config),
            'generation_config': asdict(GENERATION_CONFIG)
        }, path)

# Professional chat interface
class AdvancedChatInterface:
    def __init__(self, model: AdvancedGPT, tokenizer: AdvancedTokenizer, config: ChatConfig = CHAT_CONFIG):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.generation_config = GENERATION_CONFIG
        self.conversation_history = []
        
    def typewriter_print(self, text: str, delay: float = None):
        """Print text with typewriter effect"""
        if delay is None:
            delay = self.config.typing_delay
        
        for char in text:
            print(char, end='', flush=True)
            time.sleep(delay)
        print()
    
    def show_thinking(self):
        """Show thinking indicator"""
        if self.config.typing_delay > 0:
            print("🤔 Thinking", end='', flush=True)
            for _ in range(3):
                time.sleep(0.5)
                print(".", end='', flush=True)
            print("\r" + " " * 20 + "\r", end='', flush=True)
    
    def generate_response(self, prompt: str) -> str:
        """Generate response with context"""
        # Include conversation history for context
        context = self.config.system_prompt + "\n\n"
        for user_msg, bot_msg in self.conversation_history[-3:]:  # Last 3 exchanges
            context += f"User: {user_msg}\nAssistant: {bot_msg}\n\n"
        context += f"User: {prompt}\nAssistant:"
        
        start_tokens = self.tokenizer.encode(context)
        generated_tokens = self.model.generate(start_tokens, self.generation_config)
        
        # Extract only the new response
        response_tokens = generated_tokens[len(start_tokens):]
        response = self.tokenizer.decode(response_tokens)
        
        return response.strip()
    
    def start_chat(self):
        """Start the interactive chat"""
        print("=" * 60)
        self.typewriter_print(self.config.welcome_message, delay=0.01)
        print("=" * 60)
        
        while True:
            try:
                # Get user input
                user_input = input(f"\n👤 You: ").strip()
                
                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    self.typewriter_print("👋 Goodbye! It was great chatting with you!")
                    break
                
                if user_input.lower() == 'help':
                    self.show_help()
                    continue
                
                if user_input.lower() == 'clear':
                    self.conversation_history.clear()
                    self.typewriter_print("🧹 Conversation history cleared!")
                    continue
                
                if user_input.lower().startswith('temp '):
                    try:
                        temp = float(user_input.split()[1])
                        if 0.1 <= temp <= 2.0:
                            self.generation_config.temperature = temp
                            self.typewriter_print(f"🌡️ Temperature set to {temp}")
                        else:
                            self.typewriter_print("❌ Temperature must be between 0.1 and 2.0")
                    except:
                        self.typewriter_print("❌ Invalid format. Use: temp <value>")
                    continue
                
                if user_input.lower().startswith('length '):
                    try:
                        length = int(user_input.split()[1])
                        if 10 <= length <= 500:
                            self.generation_config.max_length = length
                            self.typewriter_print(f"📏 Max length set to {length}")
                        else:
                            self.typewriter_print("❌ Length must be between 10 and 500")
                    except:
                        self.typewriter_print("❌ Invalid format. Use: length <value>")
                    continue
                
                if not user_input:
                    continue
                
                # Generate and display response
                if self.config.show_thinking:
                    self.show_thinking()
                
                print(f"🤖 {self.config.model_name}: ", end='', flush=True)
                response = self.generate_response(user_input)
                self.typewriter_print(response)
                
                # Add to conversation history
                self.conversation_history.append((user_input, response))
                
            except KeyboardInterrupt:
                self.typewriter_print("\n👋 Goodbye! It was great chatting with you!")
                break
            except Exception as e:
                self.typewriter_print(f"❌ Error: {e}")
                self.typewriter_print("Please try again.")
    
    def show_help(self):
        """Show help information"""
        help_text = """
🔧 Available Commands:
• help     - Show this help message
• clear    - Clear conversation history  
• temp N   - Set temperature (0.1-2.0, lower=more focused, higher=more creative)
• length N - Set max response length (10-500 tokens)
• quit     - Exit the chat

💡 Tips:
• Be specific in your questions for better responses
• The model remembers the last 3 exchanges for context
• Adjust temperature for different response styles
        """
        self.typewriter_print(help_text)

# Utility functions
def load_dataset(file_path: str) -> List[str]:
    """Load and preprocess dataset"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file {file_path} not found")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Split into meaningful chunks
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    
    # Add paragraph-level chunks
    paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
    
    # Combine and deduplicate
    all_texts = list(set(sentences + paragraphs))
    
    print(f"📚 Loaded {len(all_texts)} text samples")
    return all_texts

def load_model(model_path: str) -> tuple:
    """Load trained model and tokenizer"""
    print(f"🔄 Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Recreate tokenizer
    tokenizer = AdvancedTokenizer.__new__(AdvancedTokenizer)
    tokenizer.vocab_size = checkpoint['vocab_size']
    tokenizer.word_to_idx = checkpoint['word_to_idx']
    tokenizer.idx_to_word = checkpoint['idx_to_word']
    tokenizer.pad_token = 0
    tokenizer.bos_token = 1
    tokenizer.eos_token = 2
    tokenizer.unk_token = 3
    
    # Recreate model
    model_config = ModelConfig(**checkpoint.get('model_config', asdict(MODEL_CONFIG)))
    model = AdvancedGPT(tokenizer.vocab_size, model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    # Update generation config if saved
    if 'generation_config' in checkpoint:
        global GENERATION_CONFIG
        GENERATION_CONFIG = GenerationConfig(**checkpoint['generation_config'])
    
    print(f"✅ Model loaded successfully!")
    return model, tokenizer

def save_config():
    """Save current configuration to file"""
    config_data = {
        'model': asdict(MODEL_CONFIG),
        'training': asdict(TRAINING_CONFIG),
        'generation': asdict(GENERATION_CONFIG),
        'chat': asdict(CHAT_CONFIG),
        'system': asdict(SYSTEM_CONFIG)
    }
    
    with open('gpt_config.json', 'w') as f:
        json.dump(config_data, f, indent=2)
    
    print("⚙️ Configuration saved to gpt_config.json")

def load_config():
    """Load configuration from file"""
    try:
        with open('gpt_config.json', 'r') as f:
            config_data = json.load(f)
        
        global MODEL_CONFIG, TRAINING_CONFIG, GENERATION_CONFIG, CHAT_CONFIG, SYSTEM_CONFIG
        MODEL_CONFIG = ModelConfig(**config_data['model'])
        TRAINING_CONFIG = TrainingConfig(**config_data['training'])
        GENERATION_CONFIG = GenerationConfig(**config_data['generation'])
        CHAT_CONFIG = ChatConfig(**config_data['chat'])
        SYSTEM_CONFIG = SystemConfig(**config_data['system'])
        
        print("⚙️ Configuration loaded from gpt_config.json")
    except FileNotFoundError:
        print("⚙️ No config file found, using defaults")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Advanced GPT Chat System')
    parser.add_argument('--mode', choices=['train', 'chat', 'test'], default='chat',
                       help='Mode: train new model, chat with existing, or test')
    parser.add_argument('--model', default=SYSTEM_CONFIG.model_path,
                       help='Path to model file')
    parser.add_argument('--save-config', action='store_true',
                       help='Save current configuration')
    parser.add_argument('--load-config', action='store_true',
                       help='Load configuration from file')
    
    args = parser.parse_args()
    
    # Handle configuration
    if args.save_config:
        save_config()
        return
    
    if args.load_config:
        load_config()
    
    if args.mode == 'train':
        # Training mode
        print("🎓 Training Mode")
        texts = load_dataset(SYSTEM_CONFIG.data_path)
        tokenizer = AdvancedTokenizer(texts)
        model = AdvancedGPT(tokenizer.vocab_size)
        trainer = AdvancedTrainer(model, tokenizer)
        trainer.train(texts, args.model)
        
        # Start chat after training
        choice = input("\n💬 Start chat session? (y/n): ").strip().lower()
        if choice in ['y', 'yes']:
            model, tokenizer = load_model(args.model)
            chat = AdvancedChatInterface(model, tokenizer)
            chat.start_chat()
    
    elif args.mode == 'chat':
        # Chat mode
        print("💬 Chat Mode")
        if not os.path.exists(args.model):
            print(f"❌ Model file {args.model} not found. Please train first.")
            return
        
        model, tokenizer = load_model(args.model)
        chat = AdvancedChatInterface(model, tokenizer)
        chat.start_chat()
    
    elif args.mode == 'test':
        # Test mode
        print("🧪 Test Mode")
        if not os.path.exists(args.model):
            print(f"❌ Model file {args.model} not found. Please train first.")
            return
        
        model, tokenizer = load_model(args.model)
        
        test_prompts = [
            "What is USSRO's main mission?",
            "Tell me about satellite technology",
            "How does space exploration benefit humanity?",
            "What services does USSRO offer?",
            "Explain the future of space colonization"
        ]
        
        print("\n🔬 Testing model responses:")
        print("=" * 50)
        
        for prompt in test_prompts:
            print(f"\n👤 User: {prompt}")
            print("🤖 Assistant: ", end='', flush=True)
            
            start_tokens = tokenizer.encode(prompt)
            generated_tokens = model.generate(start_tokens)
            response_tokens = generated_tokens[len(start_tokens):]
            response = tokenizer.decode(response_tokens)
            
            print(response)
            print("-" * 30)

if __name__ == "__main__":
    main()
