"""
01 - Scaled Dot-Product Attention

La base du Transformer : le mécanisme d'attention.

Formule du papier :
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Intuition :
- Q (Query) : "Ce que je cherche"
- K (Key) : "Les étiquettes des choses"
- V (Value) : "Les choses elles-mêmes"

L'attention calcule un score entre chaque query et key,
puis utilise ces scores comme poids pour combiner les values.
"""

import tensorflow as tf
import numpy as np


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Implémente : Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    
    Args:
        Q: Query de shape (batch_size, seq_len_q, d_k)
        K: Key de shape (batch_size, seq_len_k, d_k)
        V: Value de shape (batch_size, seq_len_v, d_v)
        mask: Optional mask (pour éviter d'attendre des tokens futurs, etc.)
    
    Returns:
        output: Attention output de shape (batch_size, seq_len_q, d_v)
        attention_weights: Les poids d'attention (utile pour visualiser)
    """
    
    # Étape 1 : Calculer les scores d'attention (Q @ K^T)
    # Shape : (batch_size, seq_len_q, seq_len_k)
    scores = tf.matmul(Q, K, transpose_b=True)
    
    # Étape 2 : Mettre à l'échelle par sqrt(d_k)
    d_k = tf.cast(tf.shape(K)[-1], tf.float32)
    scores = scores / tf.math.sqrt(d_k)
    
    # Étape 3 : Appliquer le masque si fourni (ex: causal mask pour le décodeur)
    if mask is not None:
        scores = scores + (mask * -1e9)  # Remplace les positions masquées par très négatif
    
    # Étape 4 : Appliquer softmax pour obtenir les poids d'attention
    # Shape : (batch_size, seq_len_q, seq_len_k)
    attention_weights = tf.nn.softmax(scores, axis=-1)
    
    # Étape 5 : Multiplier par les values
    # Shape : (batch_size, seq_len_q, d_v)
    output = tf.matmul(attention_weights, V)
    
    return output, attention_weights


# Test simple
if __name__ == "__main__":
    print("=" * 60)
    print("TEST: Scaled Dot-Product Attention")
    print("=" * 60)
    
    # Paramètres du test
    batch_size = 2
    seq_len = 4
    d_k = 8
    d_v = 8
    
    # Créer des tenseurs aléatoires
    Q = tf.random.normal((batch_size, seq_len, d_k))
    K = tf.random.normal((batch_size, seq_len, d_k))
    V = tf.random.normal((batch_size, seq_len, d_v))
    
    print(f"\nQ shape: {Q.shape}")
    print(f"K shape: {K.shape}")
    print(f"V shape: {V.shape}")
    
    # Appliquer l'attention
    output, weights = scaled_dot_product_attention(Q, K, V)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Attention weights shape: {weights.shape}")
    
    # Vérifier que les poids d'attention somment à 1
    weights_sum = tf.reduce_sum(weights, axis=-1)
    print(f"\nSomme des poids d'attention (devrait être ~1.0):")
    print(weights_sum[0, 0].numpy())  # Premier token, première séquence
    
    print("\n✓ Attention fonctionne correctement!")
    print("=" * 60)
    
    # Visualiser les poids d'attention pour le premier exemple
    print("\nPoids d'attention pour le premier token (première séquence):")
    print(weights[0, 0].numpy())
    print("\nInterprétation: Quel poids pour chaque position?")
    for pos in range(seq_len):
        weight = weights[0, 0, pos].numpy()
        print(f"  Position {pos}: {weight:.4f} {'█' * int(weight * 50)}")
