# Quick Start Guide

Get up and running with the Transformer in 5 minutes.

## 1. Install

```bash
# Clone repo
git clone <url>
cd transformers

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## 2. Run Translation Task

### Option A: Using Python Script

```python
from src.tasks.translation_task_bpe import train_translation_model, translate

# Train model (takes ~2 minutes for 50 epochs)
model = train_translation_model(epochs=50, save_weights=True)

# Translate!
text = "bonjour comment allez vous"
output = translate(model, text)
print(f"{text} → {output}")
```

### Option B: Using Jupyter Notebook (Interactive)

```bash
jupyter notebook notebooks/translation.ipynb
```

Then run the cells to:
1. Load/prepare dataset
2. Train model with visualization
3. Test translations
4. Visualize attention weights

## 3. Explore Components

```bash
jupyter notebook notebooks/exploration.ipynb
```

Interactive demonstrations of:
- Positional Encoding visualization
- Attention mechanism
- Multi-Head Attention patterns
- Full training loop

## 4. Common Commands

### Train a Model

```python
from src.tasks.translation_task_bpe import train_translation_model

model = train_translation_model(
    epochs=100,           # More epochs = better (but slower)
    batch_size=8,
    save_weights=True     # Save model.weights.h5
)
```

### Translate Text

```python
from src.tasks.translation_task_bpe import translate, load_model
from src.tokenization import BPETokenizer

# Load model and tokenizer
model = load_model()
tokenizer = BPETokenizer()
tokenizer.load_from_file("tokenizer_fr.json")

# Translate
result = translate(model, "je t'aime")
print(result)
```

### Use Beam Search (Better Quality)

```python
from src.utils.inference import BeamSearchDecoder
from src.tokenization import BPETokenizer

tokenizer = BPETokenizer()
tokenizer.load_from_file("tokenizer_en.json")

decoder = BeamSearchDecoder(model, tokenizer, beam_width=5, max_length=20)
result = decoder.decode("bonjour")
print(result)
```

## 5. File Organization

```
src/
├── models/              ← Transformer architecture
│   ├── attention.py
│   ├── transformer.py
│   └── ...
├── tokenization/        ← Tokenizer implementation
│   └── tokenizer.py
├── tasks/               ← Translation task
│   └── translation_task_bpe.py
└── utils/               ← Training & inference
    ├── training.py
    └── inference.py

notebooks/              ← Jupyter notebooks
├── exploration.ipynb   ← Learn components
└── translation.ipynb   ← Full pipeline

docs/                   ← Documentation
├── ARCHITECTURE.md     ← Deep dive
├── ENCODING_METHODS.md ← Tokenization
└── QUICKSTART.md       ← This file
```

## 6. Key Hyperparameters

Edit these in your code:

```python
# Model dimensions
d_model = 64              # Embedding dimension
num_heads = 4            # Number of attention heads
dff = 256                # Feed-forward network size

# Architecture
num_encoder_layers = 2   # Number of encoder blocks
num_decoder_layers = 2   # Number of decoder blocks

# Training
batch_size = 8
learning_rate = 0.0001
epochs = 50

# Regularization
dropout_rate = 0.1
```

**Effect of changes**:
- ↑ d_model, dff, num_layers = More powerful but slower
- ↑ dropout_rate = More regularization (slower convergence)
- ↑ learning_rate = Faster training but may diverge

## 7. Monitor Training

```python
import matplotlib.pyplot as plt
from src.tasks.translation_task_bpe import train_translation_model

model = train_translation_model(epochs=50)

# Plot training history (if saved)
plt.plot(history.history['loss'])
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.show()
```

## 8. Troubleshooting

### Issue: "Module not found"

```bash
# Make sure you're in the right directory
cd /Users/pro/Documents/Mes\ projets/Transformers

# Activate virtual environment
source .venv/bin/activate

# Install package in dev mode
pip install -e .
```

### Issue: "Out of memory"

```python
# Use smaller model
d_model = 32           # Instead of 64
batch_size = 4         # Instead of 8
num_encoder_layers = 1 # Instead of 2
```

### Issue: "Model not converging"

```python
# Try these:
learning_rate = 0.001    # Increase learning rate
num_layers = 3           # Add more layers
epochs = 100             # Train longer
dropout_rate = 0.0       # Reduce dropout (overfitting?)
```

## 9. Next Steps

1. **Read the architecture** → `docs/ARCHITECTURE.md`
2. **Understand tokenization** → `docs/ENCODING_METHODS.md`
3. **Modify the translation dataset** → Edit `TRANSLATION_PAIRS` in `translation_task_bpe.py`
4. **Experiment with hyperparameters** → Change d_model, num_layers, etc.
5. **Implement beam search** → Already done in `src/utils/inference.py`
6. **Build a web interface** → Use Flask/FastAPI to expose model API

## 10. Useful Resources

- **Original Paper**: [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- **Implementation Guide**: [Harvard NLP Guide](https://nlp.seas.upenn.edu/2018/04/03/attention.html)
- **Interactive Demos**: [Transformer Visualizer](https://cbapps.uni-bremen.de/)
- **Blog Post**: [Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)

---

**Happy learning! 🚀**
