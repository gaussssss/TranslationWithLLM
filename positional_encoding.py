"""
03 - Positional Encoding

Problème : L'attention est "permutation invariant".
Si on remet les mots dans un ordre différent, on obtient le même résultat.

Solution : Ajouter une "positional encoding" qui encode la position de chaque token.

Formule du papier :
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

Intuition :
- Chaque position a une signature unique
- Les positions proches ont des encodages similaires
- On utilise sin/cos pour créer un pattern périodique
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt


def positional_encoding(seq_len, d_model):
    """
    Crée une positional encoding matrix.
    
    Args:
        seq_len: Longueur de la séquence
        d_model: Dimension du modèle
    
    Returns:
        pe: Matrix de shape (seq_len, d_model) contenant les encodages de position
    """
    
    # Créer la matrix position
    position = np.arange(seq_len)[:, np.newaxis]  # (seq_len, 1)
    
    # Créer les diviseurs pour les exposants
    # 10000^(2i/d_model) pour i = 0, 1, ..., d_model/2
    div_term = np.exp(
        np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model)
    )  # (d_model/2,)
    
    # Créer la matrix PE
    pe = np.zeros((seq_len, d_model))
    
    # Indices pairs: sin
    pe[:, 0::2] = np.sin(position * div_term)
    
    # Indices impairs: cos
    pe[:, 1::2] = np.cos(position * div_term)
    
    return tf.constant(pe, dtype=tf.float32)


class PositionalEncoding(tf.keras.layers.Layer):
    """
    Couche qui ajoute la positional encoding à l'embedding.
    """
    
    def __init__(self, d_model, max_seq_len=5000):
        super().__init__()
        self.d_model = d_model
        
        # Pré-calculer l'encodage pour les longueurs de séquence
        self.pe = positional_encoding(max_seq_len, d_model)
    
    def call(self, x):
        """
        Args:
            x: Embedding de shape (batch_size, seq_len, d_model)
        
        Returns:
            x + positional_encoding: (batch_size, seq_len, d_model)
        """
        seq_len = tf.shape(x)[1]
        
        # Ajouter l'encodage de position
        return x + self.pe[:seq_len, :]


# Test et visualisation
if __name__ == "__main__":
    print("=" * 60)
    print("TEST: Positional Encoding")
    print("=" * 60)
    
    seq_len = 32
    d_model = 64
    
    # Générer l'encodage
    pe = positional_encoding(seq_len, d_model).numpy()
    
    print(f"\nShape de l'encodage: {pe.shape}")
    print(f"Longueur séquence: {seq_len}")
    print(f"Dimension du modèle: {d_model}")
    
    print(f"\nEncodage pour position 0 (premiers 8 dims):")
    print(pe[0, :8])
    
    print(f"\nEncodage pour position 1 (premiers 8 dims):")
    print(pe[1, :8])
    
    print(f"\nEncodage pour position 31 (premiers 8 dims):")
    print(pe[31, :8])
    
    # Visualiser la similarité
    print("\n\nSimilarité cosinus entre positions:")
    from numpy.linalg import norm
    
    pos_0 = pe[0, :]
    pos_1 = pe[1, :]
    pos_10 = pe[10, :]
    
    def cosine_sim(a, b):
        return np.dot(a, b) / (norm(a) * norm(b))
    
    print(f"Position 0 vs 1: {cosine_sim(pos_0, pos_1):.4f} (proche)")
    print(f"Position 0 vs 10: {cosine_sim(pos_0, pos_10):.4f} (plus loin)")
    print(f"Position 1 vs 10: {cosine_sim(pos_1, pos_10):.4f}")
    
    # Test de la couche
    print("\n" + "=" * 60)
    print("TEST: Couche PositionalEncoding")
    print("=" * 60)
    
    batch_size = 2
    embeddings = tf.random.normal((batch_size, seq_len, d_model))
    
    pe_layer = PositionalEncoding(d_model)
    output = pe_layer(embeddings)
    
    print(f"\nEmbedding input shape: {embeddings.shape}")
    print(f"Après positional encoding: {output.shape}")
    print(f"Plage de valeurs après: [{tf.reduce_min(output):.4f}, {tf.reduce_max(output):.4f}]")
    
    print("\n✓ Positional Encoding fonctionne!")
    print("=" * 60)
