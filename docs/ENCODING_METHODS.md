# Tokenization Methods: Complete Guide

## Overview

Before feeding text to a neural network, we must convert it to numbers. Three main approaches exist, each with different trade-offs.

## 1. One-Hot Encoding

### Definition

Each word is represented as a vector with exactly one 1 and all other 0s.

### Example

```
Vocabulary: {cat, dog, is, big, <UNK>}
Indices:     {0,  1,   2,  3,   4}

Word "cat"    → [1, 0, 0, 0, 0]
Word "dog"    → [0, 1, 0, 0, 0]
Word "is"     → [0, 0, 1, 0, 0]
Word "unknown" → [0, 0, 0, 0, 1]  (unknown token)

Sentence "cat is big" →
[[1, 0, 0, 0, 0],
 [0, 0, 1, 0, 0],
 [0, 0, 0, 1, 0]]
```

### Characteristics

| Property | Value |
|----------|-------|
| **Shape** | (seq_len, vocab_size) |
| **Sparsity** | Extremely sparse (99.9% zeros) |
| **Memory** | vocab_size × seq_len × 4 bytes |
| **Preserves Order** | ✓ Yes |
| **Handles OOV Words** | ✓ Via \<UNK\> token |

### Memory Example

```
Vocabulary size: 10,000
Sequence length: 100
One-Hot shape: (100, 10000)

Memory = 100 × 10000 × 4 bytes = 4 MB per sequence 💥
```

### Advantages

✓ Simple to understand and implement  
✓ All words have same "distance" (orthogonal)  
✓ Works fine for small ML tasks  

### Disadvantages

✗ **MASSIVE memory usage** (impractical for real NLP)  
✗ Extremely sparse (inefficient for neural networks)  
✗ Cannot capture word similarity (cat ≠ cats)  
✗ Not scalable to large vocabularies  

### When to Use

- Small vocabulary classification (< 500 words)
- Traditional ML algorithms (SVM, Naive Bayes)
- Academic exercises
- **NOT recommended** for deep learning or Transformers

### Code Implementation

```python
import numpy as np
from sklearn.preprocessing import OneHotEncoder

vocabulary = ['cat', 'dog', 'is', 'big']
encoder = OneHotEncoder(sparse=False)

# Encode individual words
cat_encoded = encoder.fit_transform([['cat']])
print(cat_encoded)  # [[1. 0. 0. 0.]]

# Encode sentence
sentence = [['cat'], ['is'], ['big']]
encoded = encoder.transform(sentence)
print(encoded.shape)  # (3, 4)
print(encoded)
# [[1. 0. 0. 0.]
#  [0. 0. 1. 0.]
#  [0. 0. 0. 1.]]
```

---

## 2. Bag of Words (BoW)

### Definition

Count the frequency of each word, ignoring order. Result is a single vector per document.

### Example

```
Vocabulary: {cat, dog, is, big}

Sentence 1: "cat is big"
→ [1, 0, 1, 1]  (cat=1, dog=0, is=1, big=1)

Sentence 2: "cat cat big"
→ [2, 0, 0, 1]  (cat=2, dog=0, is=0, big=1)

Sentence 3: "dog is is"
→ [0, 1, 2, 0]  (cat=0, dog=1, is=2, big=0)
```

### Characteristics

| Property | Value |
|----------|-------|
| **Shape** | (vocab_size,) - single vector |
| **Sparsity** | Moderate (depends on document) |
| **Memory** | vocab_size × 4 bytes |
| **Preserves Order** | ✗ NO |
| **Handles OOV Words** | ✓ Via \<UNK\> token |

### Memory Example

```
Vocabulary size: 10,000
Bag of Words shape: (10000,)

Memory = 10000 × 4 bytes = 40 KB (constant!) ✓
```

### Advantages

✓ Very efficient memory (constant regardless of sequence length)  
✓ Easy to compute TF-IDF weights  
✓ Works well for classification  
✓ Fast to train simple ML models  

### Disadvantages

✗ **LOSES WORD ORDER** (critical for understanding!)  
  - "Dog bites man" ≠ "Man bites dog" (but BoW thinks they're same)  
✗ Not suitable for sequential tasks (translation, question-answering)  
✗ Cannot capture context-dependent meanings  
✗ No position information  

### When to Use

- Text classification (sentiment, spam detection)
- Information retrieval / search
- Document similarity
- **NOT recommended** for translation, language generation, or order-sensitive tasks

### Code Implementation

```python
from sklearn.feature_extraction.text import CountVectorizer

documents = [
    "cat is big",
    "cat cat big",
    "dog is is"
]

vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(documents)

print(vectorizer.get_feature_names_out())
# ['big' 'cat' 'dog' 'is']

print(bow_matrix.toarray())
# [[1 1 0 1]
#  [1 2 0 0]
#  [0 0 1 2]]

# For single sentence
sentence = ["cat dog is big"]
single_bow = vectorizer.transform(sentence).toarray()
print(single_bow)  # [[1 1 1 1]]
```

### TF-IDF Enhancement

Bag of Words + TF-IDF (Term Frequency-Inverse Document Frequency):

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(documents)

print(tfidf_matrix.toarray())
# Weights common words lower, rare words higher
```

---

## 3. Byte-Pair Encoding (BPE) ⭐ RECOMMENDED

### Definition

Iteratively replace the most frequent pair of bytes/characters with a new token. Learn vocabulary from data.

### Example

```
Initial text: "love lovig lovem"

Iteration 1: Most common pair = "lo" → replace with "⓪"
Result: "⓪ve ⓪vig ⓪vem"

Iteration 2: Most common pair = "⓪v" → replace with "①"
Result: "①e ①ig ①em"

Iteration 3: Most common pair = "①e" → replace with "②"
Result: "② ①ig ①em"

Final vocabulary:
{l, o, v, e, d, i, g, m, ##ing, ##ed, lo, lov, love, ...}
```

### Characteristics

| Property | Value |
|----------|-------|
| **Shape** | (seq_len,) - variable length token IDs |
| **Sparsity** | No (dense integer IDs) |
| **Memory** | seq_len × 4 bytes |
| **Preserves Order** | ✓ YES |
| **Handles OOV Words** | ✓ Via subword tokens |

### Memory Example

```
Vocabulary size: 50,000 (trained from data)
Sequence length: 100 tokens (varies)

Memory = 100 × 4 bytes = 400 bytes (per sequence) ✓✓✓
```

### Advantages

✓ **VERY efficient memory** (400 bytes vs 4MB for one-hot!)  
✓ **Preserves word order** (critical!)  
✓ Handles unknown words via subword units  
✓ Learns meaningful word pieces (love, loving, loved → same root)  
✓ Automatic vocabulary learning from data  
✓ **Industry standard** (BERT, GPT-2, GPT-3, T5, LLaMA, Claude)  
✓ Can handle very large vocabularies  

### Disadvantages

✗ Less intuitive than one-hot or BoW  
✗ Requires tokenization library (tokenizers, sentencepiece)  
✗ Token boundaries may not align with words  
✗ Requires separate Embedding layer to convert IDs → vectors  

### When to Use

✓ **Always use for modern NLP!**  
- Neural Machine Translation
- Language models (GPT, BERT, T5)
- Text generation
- Any Transformer-based model
- Production systems

### Code Implementation

Using HuggingFace `tokenizers` library:

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# Create BPE tokenizer
tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = Whitespace()

# Train on corpus
trainer = BpeTrainer(vocab_size=5000, special_tokens=["<unk>", "<pad>"])
tokenizer.train_from_iterator(corpus, trainer=trainer)

# Encode text
encoded = tokenizer.encode("hello world")
print(encoded.tokens)    # ['hello', 'world']
print(encoded.ids)       # [42, 39]  (example token IDs)

# Decode back
text = tokenizer.decode(encoded.ids)
print(text)  # "hello world"
```

Or implement from scratch:

```python
class BPETokenizer:
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.bpe_pairs = []
    
    def train(self, texts):
        # Count character and pair frequencies
        vocab = {}
        for text in texts:
            words = text.split()
            for word in words:
                vocab[' '.join(list(word)) + ' </w>'] = vocab.get(..., 0) + 1
        
        # Iteratively merge most common pairs
        for i in range(self.vocab_size - 256):
            pairs = self._get_stats(vocab)
            best = max(pairs, key=pairs.get)
            vocab = self._merge_vocab(best, vocab)
            self.bpe_pairs.append(best)
    
    def encode(self, text):
        # Apply learned BPE operations
        tokens = []
        for pair in self.bpe_pairs:
            text = text.replace(' '.join(pair), ''.join(pair))
        return text.split()
```

---

## Side-by-Side Comparison

### Table

| Feature | One-Hot | Bag of Words | BPE |
|---------|---------|-------------|-----|
| **Shape** | (seq_len, vocab) | (vocab,) | (seq_len,) |
| **Memory** | 4MB | 40KB | 400B |
| **Sparsity** | Extreme | Moderate | Dense |
| **Preserves Order** | ✓ | ✗ | ✓ |
| **OOV Handling** | Via \<UNK\> | Via \<UNK\> | Via subwords |
| **Scalability** | Poor | Good | Excellent |
| **Training Speed** | Fast | Fast | Slower |
| **Model Accuracy** | OK | Good | **Excellent** |
| **Use Case** | Small ML | Classification | **Transformers** |

### Visual Comparison

```
Input: "The cat sat"

One-Hot Encoding:
[1,0,0,0,0]     (The)
[0,1,0,0,0]     (cat)
[0,0,1,0,0]     (sat)
Vocab: {The, cat, sat, dog, runs}
Memory: 3 × 5 × 4 = 60 bytes

Bag of Words:
[1, 1, 1, 0, 0]
Vocab: {The, cat, sat, dog, runs}
Memory: 5 × 4 = 20 bytes
⚠️ Loses order! "The cat sat" = "sat cat The" = "cat The sat"

BPE Encoding:
[42, 39, 58]    (The, cat, sat as token IDs)
Token IDs are learned from corpus
Memory: 3 × 4 = 12 bytes ✓
✓ Preserves order!
```

---

## Embedding Layer

**Important**: Token IDs alone don't mean anything to neural networks!

### Pipeline

```
Text Input
    ↓
Tokenizer (One-Hot / BoW / BPE)
    ↓
Token IDs [42, 39, 58]
    ↓
Embedding Layer (learned weights)
    ↓
Dense Vectors [[0.2, -0.5, ..., 0.8],
               [0.1,  0.3, ..., -0.2],
               [-0.4, 0.6, ...,  0.3]]
    ↓
Transformer / Neural Network
```

### Code

```python
import tensorflow as tf

# Token IDs from BPE: [42, 39, 58]
token_ids = tf.constant([42, 39, 58])

# Embedding layer: vocab_size → d_model
embedding = tf.keras.layers.Embedding(input_dim=5000, output_dim=64)

# Convert IDs to dense vectors
vectors = embedding(token_ids)
print(vectors.shape)  # (3, 64) - three 64-dimensional vectors
```

The embedding layer is **trained** along with the rest of the model, learning meaningful representations!

---

## Practical Recommendation

### For Your Project (Transformer)

✅ **Use BPE** (via HuggingFace tokenizers)

Why?
1. State-of-the-art for Transformers
2. Efficient memory usage
3. Handles variable-length sequences
4. Industry standard (BERT, GPT, etc.)
5. Easy to integrate with TensorFlow

```python
from src.tokenization import BPETokenizer, create_translation_tokenizers

# Train tokenizers
tokenizer_fr, tokenizer_en = create_translation_tokenizers()

# Use in training
tokens_fr = tokenizer_fr.encode("bonjour le monde")
print(tokens_fr)  # [42, 39, 58, ...]
```

---

## Summary

| Use Case | Best Choice | Reason |
|----------|------------|--------|
| **Sentiment Analysis** | Bag of Words + TF-IDF | Simple, effective for classification |
| **Machine Translation** | BPE | Preserves order, efficient |
| **Question Answering** | BPE | Needs sequence understanding |
| **Text Generation (GPT-like)** | BPE | Handles context well |
| **Small ML (< 500 words)** | One-Hot | Simple, works fine |
| **Academic Exercise** | Any | For learning purposes |
| **Production System** | BPE | Industry standard |
| **Transformers** | BPE | ONLY practical choice |

---

## References

1. [Byte Pair Encoding Paper](https://arxiv.org/abs/1508.07909)
2. [HuggingFace Tokenizers](https://huggingface.co/docs/tokenizers/)
3. [BERT Tokenization](https://huggingface.co/docs/transformers/tokenizer_summary)
4. [WordPiece Tokenization](https://arxiv.org/abs/1810.04805)
