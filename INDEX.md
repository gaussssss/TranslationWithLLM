# Project Index & File Guide

## 📁 Project Structure

```
Transformers/
├── 📄 README.md                    # Main project documentation
├── 📄 CHANGELOG.md                 # Version history and changes
├── 📄 CONTRIBUTING.md              # Contribution guidelines
├── 📄 LICENSE                      # MIT License
├── 📄 setup.py                     # Package configuration
├── 📄 requirements.txt             # Python dependencies
│
├── 📂 src/                         # Source code (main implementation)
│   ├── __init__.py                 # Package initialization
│   │
│   ├── 📂 models/                  # Core Transformer architecture
│   │   ├── __init__.py
│   │   ├── attention.py            # Scaled Dot-Product Attention
│   │   ├── multi_head_attention.py # Multi-Head Attention
│   │   ├── positional_encoding.py  # Sinusoidal Positional Encoding
│   │   ├── transformer_blocks.py   # Encoder & Decoder Blocks
│   │   └── transformer.py          # Complete Transformer Model
│   │
│   ├── 📂 tokenization/            # Text tokenization
│   │   ├── __init__.py
│   │   └── tokenizer.py            # BPE Tokenizer (HuggingFace)
│   │
│   ├── 📂 tasks/                   # Application tasks
│   │   ├── __init__.py
│   │   ├── translation_task.py     # Word-level tokenization
│   │   └── translation_task_bpe.py # BPE tokenization (RECOMMENDED)
│   │
│   └── 📂 utils/                   # Utilities
│       ├── __init__.py
│       ├── training.py             # Training loops & loss functions
│       └── inference.py            # Greedy decoding & beam search
│
├── 📂 notebooks/                   # Interactive Jupyter notebooks
│   ├── notebook_exploration.ipynb  # Explore components interactively
│   └── notebook_translation.ipynb  # Complete translation pipeline
│
├── 📂 docs/                        # Detailed documentation
│   ├── ARCHITECTURE.md             # Technical architecture details
│   ├── ENCODING_METHODS.md         # Tokenization methods comparison
│   └── QUICKSTART.md               # Quick start guide
│
├── 📂 data/                        # Training data (not committed)
│   └── .gitkeep
│
├── 📂 weights/                     # Model weights & tokenizers
│   ├── tokenizer_fr.json           # French BPE tokenizer
│   ├── tokenizer_en.json           # English BPE tokenizer
│   ├── translation_weights_bpe.weights.h5
│   └── ...
│
├── 📂 tests/                       # Unit tests
│   └── __init__.py
│
└── .gitignore                      # Git ignore rules
```

## 🎯 Quick Navigation

### For Learning
1. **Start here**: [README.md](README.md)
2. **Architecture deep-dive**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
3. **Interactive exploration**: Run `jupyter notebook notebooks/notebook_exploration.ipynb`
4. **Translation demo**: Run `jupyter notebook notebooks/notebook_translation.ipynb`

### For Understanding Tokenization
1. **Comparison of methods**: [docs/ENCODING_METHODS.md](docs/ENCODING_METHODS.md)
2. **Implementation**: [src/tokenization/tokenizer.py](src/tokenization/tokenizer.py)
3. **Usage in translation**: [src/tasks/translation_task_bpe.py](src/tasks/translation_task_bpe.py)

### For Implementation Details
1. **Attention mechanism**: [src/models/attention.py](src/models/attention.py)
2. **Multi-Head Attention**: [src/models/multi_head_attention.py](src/models/multi_head_attention.py)
3. **Positional Encoding**: [src/models/positional_encoding.py](src/models/positional_encoding.py)
4. **Transformer Blocks**: [src/models/transformer_blocks.py](src/models/transformer_blocks.py)
5. **Complete Model**: [src/models/transformer.py](src/models/transformer.py)

### For Training & Inference
1. **Training utilities**: [src/utils/training.py](src/utils/training.py)
2. **Inference strategies**: [src/utils/inference.py](src/utils/inference.py)
3. **Translation task**: [src/tasks/translation_task_bpe.py](src/tasks/translation_task_bpe.py)

## 📚 File Descriptions

### Core Architecture Files (src/models/)

| File | Purpose | Key Classes |
|------|---------|-------------|
| `attention.py` | Scaled dot-product attention | `ScaledDotProductAttention` |
| `multi_head_attention.py` | Multi-head attention mechanism | `MultiHeadAttention` |
| `positional_encoding.py` | Add position information | `PositionalEncoding` |
| `transformer_blocks.py` | Encoder and decoder blocks | `EncoderBlock`, `DecoderBlock` |
| `transformer.py` | Complete model | `Transformer`, `Encoder`, `Decoder` |

### Tokenization (src/tokenization/)

| File | Purpose | Key Classes |
|------|---------|-------------|
| `tokenizer.py` | BPE tokenization | `BPETokenizer` |

### Tasks (src/tasks/)

| File | Purpose | Key Function |
|------|---------|--------------|
| `translation_task.py` | Word-level translation | `train_translation_model()` |
| `translation_task_bpe.py` | BPE translation (recommended) | `train_translation_model()` |

### Utilities (src/utils/)

| File | Purpose | Key Functions |
|------|---------|----------------|
| `training.py` | Training infrastructure | `train_step()`, `loss_function()` |
| `inference.py` | Decoding strategies | `GreedyDecoder`, `BeamSearchDecoder` |

## 🚀 Getting Started

### Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Basic Usage
```python
from src.tasks.translation_task_bpe import train_translation_model, translate

model = train_translation_model(epochs=50)
result = translate(model, "bonjour")
print(result)
```

### Run Notebooks
```bash
jupyter notebook notebooks/notebook_translation.ipynb
```

## 📖 Documentation Map

1. **[README.md](README.md)** - Project overview, architecture diagram, results
2. **[docs/QUICKSTART.md](docs/QUICKSTART.md)** - 5-minute setup guide
3. **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** - Deep technical details, formulas
4. **[docs/ENCODING_METHODS.md](docs/ENCODING_METHODS.md)** - Tokenization methods explained
5. **[CONTRIBUTING.md](CONTRIBUTING.md)** - How to contribute
6. **[CHANGELOG.md](CHANGELOG.md)** - Version history

## 📊 Model Information

| Aspect | Value |
|--------|-------|
| **Framework** | TensorFlow 2.16+ |
| **Model Type** | Encoder-Decoder Transformer |
| **Parameters** | ~650K |
| **d_model** | 64 |
| **Attention Heads** | 4 |
| **Encoder Layers** | 2 |
| **Decoder Layers** | 2 |
| **Max Sequence Length** | 100 |
| **Tokenization** | BPE (Byte-Pair Encoding) |
| **Task** | French → English Translation |
| **Dataset Size** | 29 sentence pairs |
| **Training Epochs** | 50 (configurable) |
| **Final Accuracy** | 76% |

## 🔗 External References

- **Original Paper**: [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- **HuggingFace Tokenizers**: [Documentation](https://huggingface.co/docs/tokenizers/)
- **TensorFlow**: [Documentation](https://www.tensorflow.org/api_docs)
- **Blog**: [Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)

## 📝 Key Concepts

- **Attention**: "What parts of the input are relevant for this output?"
- **Multi-Head**: Multiple attention mechanisms in parallel
- **Positional Encoding**: How to make Transformers understand order
- **Encoder-Decoder**: Input processing + output generation
- **BPE**: Efficient tokenization for deep learning
- **Greedy Decoding**: Fast but lower quality generation
- **Beam Search**: Slower but higher quality generation

## 🎓 Learning Path

### Beginner
1. Read [README.md](README.md) for overview
2. Run basic translation example in Python
3. Explore [docs/QUICKSTART.md](docs/QUICKSTART.md)

### Intermediate
1. Run `notebooks/notebook_exploration.ipynb` to visualize components
2. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) section by section
3. Modify hyperparameters in `translation_task_bpe.py` and observe results
4. Study [docs/ENCODING_METHODS.md](docs/ENCODING_METHODS.md)

### Advanced
1. Implement a new inference strategy in [src/utils/inference.py](src/utils/inference.py)
2. Modify the model architecture in [src/models/transformer.py](src/models/transformer.py)
3. Add a new task (e.g., different language pair)
4. Optimize training with mixed precision or gradient accumulation

## 💡 Tips

- 🔍 **Search for class/function names** in the source files
- 📓 **Use notebooks** for interactive learning
- 🧪 **Experiment with hyperparameters** to understand their effects
- 📖 **Read docstrings** in the Python files
- 🤝 **Review the original paper** for theoretical understanding

## ❓ Questions?

- Check the [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines
- Open an issue in the repository
- Refer to external resources (papers, blogs, tutorials)

---

**Version**: 1.0.0  
**Last Updated**: 2026-01-19  
**License**: MIT
