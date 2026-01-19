"""
05 - Transformer Complet

On assemble tout :
- Embeddings + Positional Encoding
- Stack of Encoder Blocks
- Stack of Decoder Blocks
- Output Linear Layer + Softmax

Architecture complète du papier.
"""

import tensorflow as tf
from .positional_encoding import PositionalEncoding
from .transformer_blocks import (
    EncoderBlock, DecoderBlock,
    create_padding_mask, create_look_ahead_mask
)


class Encoder(tf.keras.layers.Layer):
    """
    Stack d'Encoder Blocks.
    """
    
    def __init__(self, num_layers, d_model, num_heads, dff, vocab_size, dropout_rate=0.1):
        super().__init__()
        
        # Embedding + Positional Encoding
        self.embedding = tf.keras.layers.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Stack de encoder blocks
        self.enc_layers = [
            EncoderBlock(d_model, num_heads, dff, dropout_rate)
            for _ in range(num_layers)
        ]
        
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
    
    def call(self, x, mask=None, training=False):
        """
        Args:
            x: (batch_size, seq_len) - indices de tokens
            mask: Optional padding mask
            training: Whether in training mode
        
        Returns:
            output: (batch_size, seq_len, d_model)
        """
        seq_len = tf.shape(x)[1]
        
        # Embedding
        x = self.embedding(x)
        x = x * tf.math.sqrt(tf.cast(tf.shape(x)[-1], tf.float32))  # Scale
        
        # Positional Encoding
        x = self.pos_encoding(x)
        x = self.dropout(x, training=training)
        
        # Pass through encoder blocks
        for enc_layer in self.enc_layers:
            x = enc_layer(x, mask=mask, training=training)
        
        return x


class Decoder(tf.keras.layers.Layer):
    """
    Stack de Decoder Blocks.
    """
    
    def __init__(self, num_layers, d_model, num_heads, dff, vocab_size, dropout_rate=0.1):
        super().__init__()
        
        # Embedding + Positional Encoding
        self.embedding = tf.keras.layers.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Stack de decoder blocks
        self.dec_layers = [
            DecoderBlock(d_model, num_heads, dff, dropout_rate)
            for _ in range(num_layers)
        ]
        
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
    
    def call(self, x, encoder_output, 
             look_ahead_mask=None, padding_mask=None, training=False):
        """
        Args:
            x: (batch_size, seq_len) - indices de tokens
            encoder_output: (batch_size, enc_seq_len, d_model)
            look_ahead_mask: Causal mask
            padding_mask: Padding mask pour la cross-attention
            training: Whether in training mode
        
        Returns:
            output: (batch_size, seq_len, d_model)
        """
        seq_len = tf.shape(x)[1]
        
        # Embedding
        x = self.embedding(x)
        x = x * tf.math.sqrt(tf.cast(tf.shape(x)[-1], tf.float32))  # Scale
        
        # Positional Encoding
        x = self.pos_encoding(x)
        x = self.dropout(x, training=training)
        
        # Pass through decoder blocks
        for dec_layer in self.dec_layers:
            x = dec_layer(x, encoder_output, 
                         look_ahead_mask, padding_mask, training=training)
        
        return x


class Transformer(tf.keras.Model):
    """
    Le Transformer complet selon le papier "Attention is All You Need".
    """
    
    def __init__(self, num_layers, d_model, num_heads, dff,
                 input_vocab_size, target_vocab_size, dropout_rate=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.target_vocab_size = target_vocab_size
        
        self.encoder = Encoder(num_layers, d_model, num_heads, dff,
                               input_vocab_size, dropout_rate)
        self.decoder = Decoder(num_layers, d_model, num_heads, dff,
                               target_vocab_size, dropout_rate)
        
        # Couche finale : projet vers vocab_size
        self.final_layer = tf.keras.layers.Dense(target_vocab_size)
    
    def call(self, inputs, training=False):
        """
        Args:
            inputs: Tuple de (input_ids, target_ids)
                input_ids: (batch_size, input_seq_len)
                target_ids: (batch_size, target_seq_len)
            training: Whether in training mode
        
        Returns:
            logits: (batch_size, target_seq_len, target_vocab_size)
        """
        input_ids, target_ids = inputs
        
        # Encoder
        encoder_output = self.encoder(input_ids, training=training)
        
        # Decoder
        # Créer le look-ahead mask
        target_seq_len = tf.shape(target_ids)[1]
        look_ahead_mask = create_look_ahead_mask(target_seq_len)
        look_ahead_mask = look_ahead_mask[tf.newaxis, tf.newaxis, :, :]
        
        decoder_output = self.decoder(
            target_ids, encoder_output,
            look_ahead_mask=look_ahead_mask,
            training=training
        )
        
        # Output layer
        logits = self.final_layer(decoder_output)
        
        return logits


# Test
if __name__ == "__main__":
    print("=" * 60)
    print("TEST: Transformer Complet")
    print("=" * 60)
    
    # Paramètres (plus petits pour le test)
    num_layers = 2
    d_model = 64
    num_heads = 4
    dff = 256
    input_vocab_size = 100
    target_vocab_size = 100
    batch_size = 2
    input_seq_len = 8
    target_seq_len = 8
    
    # Créer le modèle
    transformer = Transformer(
        num_layers, d_model, num_heads, dff,
        input_vocab_size, target_vocab_size
    )
    
    # Inputs
    input_ids = tf.random.uniform((batch_size, input_seq_len), 
                                   maxval=input_vocab_size, dtype=tf.int32)
    target_ids = tf.random.uniform((batch_size, target_seq_len),
                                    maxval=target_vocab_size, dtype=tf.int32)
    
    print(f"\nInput shape: {input_ids.shape}")
    print(f"Target shape: {target_ids.shape}")
    
    # Forward pass
    logits = transformer((input_ids, target_ids), training=True)
    
    print(f"Output logits shape: {logits.shape}")
    print(f"Expected shape: ({batch_size}, {target_seq_len}, {target_vocab_size})")
    
    # Vérifier les probabilités
    probabilities = tf.nn.softmax(logits, axis=-1)
    print(f"\nProbabilities range: [{tf.reduce_min(probabilities):.4f}, {tf.reduce_max(probabilities):.4f}]")
    print(f"Probabilité moyenne par position: {tf.reduce_mean(probabilities[0, 0, :]):.4f}")
    
    print("\n✓ Transformer complet fonctionne!")
    print("=" * 60)
