# Transformer Architecture Details

## Overview

This document provides a deep dive into the Transformer architecture implementation.

## Components

### 1. Scaled Dot-Product Attention

The fundamental building block of Transformers.

```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

Where:
- **Q** (Query): What we're looking for
- **K** (Key): What we're searching in
- **V** (Value): The actual information to aggregate

**Why scale by √d_k?** Prevents gradients from exploding when d_k is large.

**Implementation** (`src/models/attention.py`):
```python
def scaled_dot_product_attention(q, k, v, mask=None):
    # Compute attention scores
    matmul_qk = tf.matmul(q, k, transpose_b=True)
    # Scale
    d_k = tf.cast(tf.shape(k)[-1], tf.float32)
    scaled_attention_logits = matmul_qk / tf.math.sqrt(d_k)
    # Apply mask (optional)
    if mask is not None:
        scaled_attention_logits += (mask * -1e9)
    # Apply softmax to get attention weights
    attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
    # Weighted sum of values
    output = tf.matmul(attention_weights, v)
    return output, attention_weights
```

### 2. Multi-Head Attention

Allows the model to attend to information from different representation subspaces.

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O

where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
```

**Benefits**:
- ✓ Parallel computation (4 heads simultaneously)
- ✓ Different heads learn different attention patterns
- ✓ More robust representations

**Implementation** (`src/models/multi_head_attention.py`):
```python
class MultiHeadAttention(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.depth = d_model // num_heads
        
        self.wq = tf.keras.layers.Dense(d_model)
        self.wk = tf.keras.layers.Dense(d_model)
        self.wv = tf.keras.layers.Dense(d_model)
        self.dense = tf.keras.layers.Dense(d_model)
    
    def split_heads(self, x, batch_size):
        # (batch_size, seq_len, d_model) → (batch_size, num_heads, seq_len, depth)
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])
```

### 3. Positional Encoding

Transformers have no built-in notion of sequential order (unlike RNNs). Positional information is added using sinusoidal waves.

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**Why sinusoids?**
- ✓ Unique for each position
- ✓ Smooth periodic patterns
- ✓ Can extrapolate to longer sequences

**Visualization** (d_model=64, seq_len=100):
```
Position → Pattern of sin/cos waves
     0 → [1, 0, 1, 0, ...]
    50 → [0.5, 0.8, ...]
   100 → [-0.4, 0.9, ...]
```

**Implementation** (`src/models/positional_encoding.py`):
```python
class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, position, d_model):
        super().__init__()
        self.d_model = d_model
        
        angle_rads = self.get_angles(
            np.arange(position)[:, np.newaxis],
            np.arange(d_model)[np.newaxis, :],
            d_model
        )
        
        # Apply sin to even indices, cos to odd indices
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        
        self.pos_encoding = angle_rads[np.newaxis, ...]
```

### 4. Feed-Forward Network (FFN)

Simple fully-connected network applied to each position separately.

```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```

**Why separate from attention?**
- ✓ Adds non-linearity
- ✓ Increases model capacity
- ✓ Applied pointwise (same weights at every position)

**Implementation** (in `transformer_blocks.py`):
```python
def point_wise_feed_forward_network(d_model, dff):
    return tf.keras.Sequential([
        tf.keras.layers.Dense(dff, activation='relu'),  # Expand
        tf.keras.layers.Dense(d_model)                   # Contract
    ])
```

### 5. Encoder Block

Combines Multi-Head Attention with FFN.

```
EncoderBlock(x) = LayerNorm(x + FFN(LayerNorm(x + MultiHeadAttn(x))))
```

**Components**:
1. **Multi-Head Attention** - Allows tokens to attend to each other
2. **Add & Norm** - Residual connection + Layer normalization
3. **Feed-Forward** - Non-linear transformation
4. **Add & Norm** - Another residual connection

**Why residuals?** Allow gradients to flow back more easily (help with deep networks).

### 6. Decoder Block

Similar to Encoder but with additional Encoder-Decoder Attention.

```
DecoderBlock(x, encoder_output) = 
    LayerNorm(x + MultiHeadAttn_Self(x)) +
    LayerNorm(x + MultiHeadAttn_Cross(x, encoder_output)) +
    LayerNorm(x + FFN(x))
```

**Three attention sub-layers**:
1. **Masked Self-Attention** - Decoder attends to previous tokens only (causality)
2. **Cross-Attention** - Decoder attends to encoder output (what was input)
3. **Feed-Forward** - Pointwise transformation

### 7. Complete Transformer

```
Encoder:
  Input Tokens
     ↓
  Embedding (learned)
     ↓
  + Positional Encoding
     ↓
  [EncoderBlock] × N
     ↓
  Encoder Output

Decoder:
  Target Tokens (shifted right)
     ↓
  Embedding
     ↓
  + Positional Encoding
     ↓
  [DecoderBlock] × M  (with encoder output)
     ↓
  Linear Layer (vocab_size)
     ↓
  Softmax
     ↓
  Probability Distribution
```

## Training Process

### Loss Function

**Cross-Entropy Loss** (standard for classification):

```python
def loss_function(real, pred):
    # real: (batch_size, seq_len)
    # pred: (batch_size, seq_len, vocab_size)
    
    loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=real, logits=pred
    )
    mask = tf.cast(tf.not_equal(real, 0), tf.float32)
    loss *= mask
    return tf.reduce_mean(loss)
```

### Training Loop

```python
def train_step(model, src, tgt, optimizer):
    with tf.GradientTape() as tape:
        # Create masks
        src_mask = create_masks(src)
        tgt_mask = create_masks(tgt)
        
        # Forward pass
        predictions = model(src, tgt, src_mask, tgt_mask, training=True)
        
        # Compute loss
        loss = loss_function(tgt[:, 1:], predictions)
    
    # Backprop
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    return loss
```

## Masking

### Padding Mask

Prevents attention to padding tokens:
```python
def create_padding_mask(seq):
    # seq: (batch_size, seq_len)
    mask = tf.cast(tf.math.equal(seq, 0), tf.float32)
    return mask[:, tf.newaxis, tf.newaxis, :]  # → (batch, 1, 1, seq_len)
```

### Look-Ahead Mask

Prevents the decoder from attending to future tokens:
```python
def create_look_ahead_mask(size):
    mask = 1 - tf.linalg.band_part(tf.ones((size, size)), -1, 0)
    return mask
```

## Inference

### Greedy Decoding

Generate one token at a time, always picking the highest probability token:

```python
def greedy_decode(model, encoder_input, max_len):
    encoder_output = model.encoder(encoder_input)
    
    decoder_input = tf.ones((1, 1)) * START_TOKEN
    
    for _ in range(max_len):
        logits = model(encoder_input, decoder_input)
        next_token = tf.argmax(logits[:, -1, :], axis=-1, output_type=tf.int32)
        decoder_input = tf.concat([decoder_input, [next_token]], axis=1)
        
        if next_token[0] == END_TOKEN:
            break
    
    return decoder_input
```

### Beam Search

Keep top-K hypotheses and expand the most promising ones:

```
Iteration 1: ["bonjour"]       (score: -2.3)
Iteration 2: ["bonjour comment"] (score: -3.5)
             ["bonjour s'il"] (score: -3.7)
Iteration 3: ["bonjour comment allez"] (score: -4.8)
             ["bonjour comment ca"] (score: -4.9)
```

## Key Insights

1. **Attention = Lookup** - Find relevant information from context
2. **Multi-Head = Multiple Views** - Different attention patterns simultaneously
3. **Positional Encoding = Position Awareness** - Know where information comes from
4. **Residuals = Easy Training** - Gradients flow more smoothly
5. **Masking = Causality** - Decoder can't cheat by looking ahead

## Performance Characteristics

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Self-Attention | O(n²) | Quadratic in sequence length |
| Multi-Head (h heads) | O(n² × d/h) | Per-head dimension d/h |
| Feed-Forward | O(n × d × dff) | Linear in sequence length |
| **Total per block** | **O(n²)** | Bottleneck is attention |

**Why sequence length matters**: Doubling sequence length = 4x memory for attention!

## Common Issues & Solutions

### Issue: Gradients Exploding
- **Solution**: Gradient clipping, layer normalization

### Issue: Slow Training on Long Sequences
- **Solution**: Use efficient attention variants (Linear Transformer, Linformer)

### Issue: Model Underfitting
- **Solution**: Increase model size (d_model, dff, num_layers)

### Issue: Mode Collapse (Always Same Output)
- **Solution**: Increase dropout, add noise to embeddings

## Further Reading

- Original Paper: [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- Implementation: [Harvard NLP](https://nlp.seas.upenn.edu/2018/04/03/attention.html)
- Visualization: [Transformer Interpretability](https://transformer-circuits.pub/)
