# USSRO Assistant - Advanced GPT Chat System
Developed a specialized AI assistant for the Universe Space Science Research Organisation (USSRO) modeled after advanced LLM architectures. Conducted end-to-end research on model training and fine-tuning processes using specialized space science datasets to analyze large-scale language model behavior and system limitations.
## 🚀 Features

- **Professional Chat Interface**: Typewriter effect, conversation memory, beautiful formatting
- **Easy Configuration**: All settings in one place with dataclass configuration
- **Advanced Generation**: Top-k and nucleus (top-p) sampling, repetition penalty
- **Multiple Modes**: Train, chat, and test modes
- **GPU/CPU Support**: Automatic device detection with fallback options
- **Model Checkpointing**: Automatic saving of best models and periodic checkpoints
- **Conversation Context**: Remembers last 3 exchanges for coherent responses

## 📁 Project Structure

```
ai_model_traning/
├── advanced_gpt.py          # Main advanced GPT implementation
├── improved_gpt.py          # Improved version with word-level tokenization
├── microgpt_pytorch.py      # PyTorch version with GPU support
├── microgpt.py              # Original pure Python implementation
├── input.txt                # Training dataset (USSRO space science content)
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🛠️ Installation

1. **Install Dependencies**:
```bash
pip install -r requirements.txt
```

2. **Prepare Dataset**:
Place your training text in `input.txt`. The dataset should contain relevant content about your topic (e.g., space science, USSRO missions, etc.).

## ⚙️ Configuration

All settings are configured at the top of `advanced_gpt.py` in the configuration classes:

### Model Configuration
```python
@dataclass
class ModelConfig:
    n_embd: int = 128           # Embedding dimension
    n_head: int = 4             # Number of attention heads
    n_layer: int = 2             # Number of transformer layers
    block_size: int = 64          # Maximum sequence length
    dropout: float = 0.1         # Dropout rate
    vocab_min_freq: int = 1      # Minimum word frequency
```

### Training Configuration
```python
@dataclass
class TrainingConfig:
    batch_size: int = 4
    num_epochs: int = 50
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    save_every: int = 10
```

### Generation Configuration
```python
@dataclass
class GenerationConfig:
    temperature: float = 0.1     # 0.1-2.0 (lower=more focused, higher=more creative)
    top_k: int = 50             # Top-k sampling
    top_p: float = 0.9          # Nucleus sampling
    max_length: int = 100        # Maximum response length
    repetition_penalty: float = 1.1  # Prevent repetition
```

### Chat Configuration
```python
@dataclass
class ChatConfig:
    model_name: str = "USSRO-Assistant"
    system_prompt: str = "You are USSRO Assistant..."
    typing_delay: float = 0.02   # Typewriter effect speed
    show_thinking: bool = True    # Show "Thinking..." indicator
```

## 🎮 Usage

### Train New Model
```bash
python advanced_gpt.py --mode train
```

### Start Chatting
```bash
python advanced_gpt.py --mode chat
```

### Test Model
```bash
python advanced_gpt.py --mode test
```

### Use Custom Model Path
```bash
python advanced_gpt.py --mode chat --model my_model.pth
```

### Save/Load Configuration
```bash
python advanced_gpt.py --save-config
python advanced_gpt.py --load-config
```

## 💬 Chat Commands

During chat mode, you can use these commands:

- `help` - Show all available commands
- `temp <value>` - Set temperature (0.1-2.0)
  - Example: `temp 0.8` for more creative responses
- `length <value>` - Set max response length (10-500 tokens)
  - Example: `length 150` for longer responses
- `clear` - Clear conversation history
- `quit` or `exit` - Exit the chat

## 📊 Model Architecture

The model uses a Transformer-based architecture:

- **Token Embedding**: Maps tokens to dense vectors
- **Position Embedding**: Adds positional information
- **Transformer Layers**: Multi-head self-attention with feed-forward networks
- **Layer Normalization**: Pre-norm for training stability
- **Output Head**: Projects to vocabulary logits

### Key Features:
- Weight tying between embedding and output layers
- GELU activation function
- Dropout for regularization
- Gradient clipping for training stability

## 🔧 Troubleshooting

### CUDA Errors
If you encounter CUDA errors, the system automatically falls back to CPU. You can also force CPU by setting:
```python
SYSTEM_CONFIG.device = "cpu"
```

### Poor Responses
- Increase training epochs
- Adjust temperature (try 0.3-0.8)
- Ensure dataset is large and diverse
- Check vocabulary size (should be 200-500 words)

### Memory Issues
- Reduce `n_embd`, `n_layer`, or `block_size`
- Decrease `batch_size`
- Use CPU instead of GPU

## 📈 Training Tips

1. **Dataset Quality**: Ensure your training data is clean and relevant
2. **Vocabulary Size**: Keep between 200-500 words for small datasets
3. **Learning Rate**: Start with 5e-4, adjust if loss doesn't decrease
4. **Batch Size**: Smaller batches (2-4) work better for small datasets
5. **Epochs**: Train until loss plateaus (usually 30-100 epochs)

## 🎯 Customization

### Change Model Personality
Edit the `system_prompt` in `ChatConfig`:
```python
system_prompt: str = "You are a helpful space science assistant..."
```

### Adjust Response Style
- **More Creative**: Increase `temperature` to 0.8-1.0
- **More Focused**: Decrease `temperature` to 0.1-0.3
- **Less Repetitive**: Increase `repetition_penalty` to 1.3-1.5

### Change Typing Speed
```python
typing_delay: float = 0.01   # Faster
typing_delay: float = 0.05   # Slower
```

## 📚 Dataset Format

The `input.txt` file should contain your training data. Each line or paragraph is treated as a separate training sample. For best results:

- Use clear, complete sentences
- Include relevant terminology
- Maintain consistent formatting
- Remove excessive whitespace

## 🔬 Model Files

- `advanced_model.pth` - Main trained model
- `advanced_model.pth_epoch_N` - Periodic checkpoints
- `gpt_config.json` - Saved configuration (optional)

## 🤝 Contributing

To improve the model:

1. Add more training data to `input.txt`
2. Experiment with different hyperparameters
3. Try different model architectures
4. Adjust generation parameters for better responses

## 📝 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- Inspired by GPT architecture and ChatGPT interface
- Built with PyTorch
- USSRO space science content for training data

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review configuration settings
3. Ensure dependencies are installed
4. Verify dataset format

---

**Note**: This is a demonstration project. For production use, consider using larger models (GPT-3, GPT-4, etc.) or fine-tuning open-source models (LLaMA, Mistral, etc.) for better performance.
