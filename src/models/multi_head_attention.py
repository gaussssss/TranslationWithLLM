"""
02 - Multi-Head Attention

L'insight clé : au lieu d'avoir UNE attention, on en a H (heads) en parallèle.
Chaque head apprend des relations différentes.

Formule :
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    où head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

Intuition :
- head_1 pourrait apprendre les relations syntaxiques
- head_2 pourrait apprendre les relations sémantiques
- head_3 pourrait chercher les dépendances longue distance
- etc.
"""

import tensorflow as tf
from .attention import scaled_dot_product_attention


class MultiHeadAttention(tf.keras.layers.Layer):
    """
    Implémente Multi-Head Attention selon le papier.
    """
    
    def __init__(self, d_model, num_heads):
        """
        Args:
            d_model: Dimension d'embedding (ex: 512)
            num_heads: Nombre de têtes (ex: 8)
        """
        super().__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        
        # d_model doit être divisible par num_heads
        assert d_model % num_heads == 0, f"{d_model} n'est pas divisible par {num_heads}"
        
        self.d_k = d_model // num_heads  # Dimension de chaque head
        
        # Projections linéaires pour Q, K, V
        self.W_q = tf.keras.layers.Dense(d_model)
        self.W_k = tf.keras.layers.Dense(d_model)
        self.W_v = tf.keras.layers.Dense(d_model)
        
        # Projection linéaire en sortie
        self.W_o = tf.keras.layers.Dense(d_model)
    
    def split_heads(self, x, batch_size):
        """
        Divise l'input de shape (batch_size, seq_len, d_model)
        en (batch_size, num_heads, seq_len, d_k)
        
        Cela permet de faire l'attention en parallèle sur chaque head.
        """
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.d_k))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, Q, K, V, mask=None):
        """
        Args:
            Q: (batch_size, seq_len_q, d_model)
            K: (batch_size, seq_len_k, d_model)
            V: (batch_size, seq_len_v, d_model)
            mask: Optional mask
        
        Returns:
            output: (batch_size, seq_len_q, d_model)
            attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        batch_size = tf.shape(Q)[0]
        
        # Étape 1 : Appliquer les projections linéaires
        Q = self.W_q(Q)  # (batch_size, seq_len_q, d_model)
        K = self.W_k(K)  # (batch_size, seq_len_k, d_model)
        V = self.W_v(V)  # (batch_size, seq_len_v, d_model)
        
        # Étape 2 : Diviser en heads
        Q = self.split_heads(Q, batch_size)  # (batch_size, num_heads, seq_len_q, d_k)
        K = self.split_heads(K, batch_size)  # (batch_size, num_heads, seq_len_k, d_k)
        V = self.split_heads(V, batch_size)  # (batch_size, num_heads, seq_len_v, d_k)
        
        # Étape 3 : Appliquer l'attention sur chaque head en parallèle
        scaled_attention, attention_weights = scaled_dot_product_attention(
            Q, K, V, mask
        )
        # scaled_attention: (batch_size, num_heads, seq_len_q, d_k)
        # attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        
        # Étape 4 : Concaténer les heads
        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(
            scaled_attention,
            (batch_size, -1, self.d_model)
        )
        # (batch_size, seq_len_q, d_model)
        
        # Étape 5 : Appliquer la projection linéaire finale
        output = self.W_o(concat_attention)  # (batch_size, seq_len_q, d_model)
        
        return output, attention_weights


# Test simple
if __name__ == "__main__":
    print("=" * 60)
    print("TEST: Multi-Head Attention")
    print("=" * 60)
    
    # Paramètres
    batch_size = 2
    seq_len = 4
    d_model = 64
    num_heads = 8
    
    # Créer la couche
    mha = MultiHeadAttention(d_model, num_heads)
    
    # Créer des inputs
    Q = tf.random.normal((batch_size, seq_len, d_model))
    K = tf.random.normal((batch_size, seq_len, d_model))
    V = tf.random.normal((batch_size, seq_len, d_model))
    
    print(f"\nInput Q shape: {Q.shape}")
    print(f"d_model: {d_model}")
    print(f"num_heads: {num_heads}")
    print(f"d_k per head: {d_model // num_heads}")
    
    # Forward pass
    output, weights = mha(Q, K, V)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Attention weights shape: {weights.shape}")
    
    print("\n✓ Multi-Head Attention fonctionne!")
    print(f"\nChaque tête apprend potentiellement:")
    print(f"  - head 0: relations syntaxiques?")
    print(f"  - head 1: relations sémantiques?")
    print(f"  - head 2: dépendances longue distance?")
    print(f"  - ...")
    print("=" * 60)
