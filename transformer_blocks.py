"""
04 - Transformer Blocks

Maintenant on assemble les pièces :
- Multi-Head Attention
- Feed Forward Network
- Normalization
- Residual connections

Chaque bloc (Encoder et Decoder) a la structure :
    
    Encoder Block:
        input -> MultiHeadAttn -> Add & Norm -> FFN -> Add & Norm -> output
    
    Decoder Block:
        input -> MaskedMultiHeadAttn -> Add & Norm
              -> CrossMultiHeadAttn -> Add & Norm
              -> FFN -> Add & Norm
              -> output
"""

import tensorflow as tf
from multi_head_attention import MultiHeadAttention


def feed_forward_network(d_model, dff):
    """
    Feed Forward Network du papier.
    
    Formule : FFN(x) = max(0, xW1 + b1)W2 + b2
    
    C'est juste : Linear -> ReLU -> Linear
    """
    return tf.keras.Sequential([
        tf.keras.layers.Dense(dff, activation='relu'),  # Expand
        tf.keras.layers.Dense(d_model)  # Project back
    ])


class EncoderBlock(tf.keras.layers.Layer):
    """
    Bloc Encoder du Transformer.
    """
    
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1):
        super().__init__()
        
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = feed_forward_network(d_model, dff)
        
        # Layer Normalization
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        
        # Dropout
        self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
        self.dropout2 = tf.keras.layers.Dropout(dropout_rate)
    
    def call(self, x, mask=None, training=False):
        """
        Args:
            x: (batch_size, seq_len, d_model)
            mask: Optional mask
            training: Whether in training mode
        
        Returns:
            output: (batch_size, seq_len, d_model)
        """
        
        # Multi-Head Attention
        print("x shape:", x.shape)
        attn_output, _ = self.mha(x, x, x, mask)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)  # Add & Norm
        
        # Feed Forward Network
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)  # Add & Norm
        
        return out2


class DecoderBlock(tf.keras.layers.Layer):
    """
    Bloc Decoder du Transformer.
    """
    
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1):
        super().__init__()
        
        self.mha1 = MultiHeadAttention(d_model, num_heads)  # Self-attention masquée
        self.mha2 = MultiHeadAttention(d_model, num_heads)  # Cross-attention
        self.ffn = feed_forward_network(d_model, dff)
        
        # Layer Normalization
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        
        # Dropout
        self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
        self.dropout2 = tf.keras.layers.Dropout(dropout_rate)
        self.dropout3 = tf.keras.layers.Dropout(dropout_rate)
    
    def call(self, x, encoder_output, 
             look_ahead_mask=None, padding_mask=None, training=False):
        """
        Args:
            x: Decoder input (batch_size, seq_len_dec, d_model)
            encoder_output: Encoder output (batch_size, seq_len_enc, d_model)
            look_ahead_mask: Causal mask pour le self-attention
            padding_mask: Mask pour les tokens padding dans la cross-attention
            training: Whether in training mode
        
        Returns:
            output: (batch_size, seq_len_dec, d_model)
        """
        
        # Masked Self-Attention
        attn_output1, _ = self.mha1(x, x, x, look_ahead_mask)
        attn_output1 = self.dropout1(attn_output1, training=training)
        out1 = self.layernorm1(x + attn_output1)  # Add & Norm
        
        # Cross-Attention (decoder attends to encoder)
        attn_output2, _ = self.mha2(out1, encoder_output, encoder_output, padding_mask)
        attn_output2 = self.dropout2(attn_output2, training=training)
        out2 = self.layernorm2(out1 + attn_output2)  # Add & Norm
        
        # Feed Forward Network
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)
        out3 = self.layernorm3(out2 + ffn_output)  # Add & Norm
        
        return out3


# Masks utiles

def create_padding_mask(seq):
    """
    Crée un masque pour les tokens padding (de valeur 0).
    """
    mask = tf.cast(tf.math.equal(seq, 0), tf.float32)
    return mask[:, tf.newaxis, tf.newaxis, :]  # (batch_size, 1, 1, seq_len)


def create_look_ahead_mask(size):
    """
    Crée un masque causal pour éviter que les tokens regardent les tokens futurs.
    """
    mask = 1 - tf.linalg.band_part(tf.ones((size, size)), -1, 0)
    return mask  # (size, size)


# Test
if __name__ == "__main__":
    print("=" * 60)
    print("TEST: Transformer Blocks")
    print("=" * 60)
    
    # Paramètres
    d_model = 64
    num_heads = 4
    dff = 256
    batch_size = 2
    seq_len = 8
    
    # Test EncoderBlock
    print("\n1. EncoderBlock")
    encoder_block = EncoderBlock(d_model, num_heads, dff)
    x = tf.random.normal((batch_size, seq_len, d_model))
    output = encoder_block(x, training=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print("✓ EncoderBlock OK")
    
    # Test DecoderBlock
    print("\n2. DecoderBlock")
    decoder_block = DecoderBlock(d_model, num_heads, dff)
    decoder_input = tf.random.normal((batch_size, seq_len, d_model))
    encoder_output = tf.random.normal((batch_size, seq_len, d_model))
    
    output = decoder_block(decoder_input, encoder_output, training=True)
    
    print(f"Decoder input shape: {decoder_input.shape}")
    print(f"Encoder output shape: {encoder_output.shape}")
    print(f"Decoder output shape: {output.shape}")
    print("✓ DecoderBlock OK")
    
    # Test masques
    print("\n3. Masques")
    seq = tf.constant([[1, 2, 3, 0, 0]])  # Séquence avec padding
    padding_mask = create_padding_mask(seq)
    print(f"Padding mask shape: {padding_mask.shape}")
    
    look_ahead_mask = create_look_ahead_mask(seq_len)
    print(f"Look-ahead mask shape: {look_ahead_mask.shape}")
    print(f"Look-ahead mask (pour seq_len=4):\n{look_ahead_mask[:4, :4]}")
    
    print("\n✓ Tous les blocs fonctionnent!")
    print("=" * 60)
