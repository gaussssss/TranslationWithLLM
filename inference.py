"""
07 - Inference

Utiliser le modèle entraîné pour faire des prédictions.

Stratégies :
1. Greedy decoding : choisir le token le plus probable
2. Beam search : explorer plusieurs hypothèses
"""

import tensorflow as tf
import numpy as np
from transformer import Transformer
from transformer_blocks import create_look_ahead_mask


def greedy_decode(transformer, encoder_input, max_len, vocab_size):
    """
    Décodage glouton (greedy).
    
    À chaque étape, on choisit le token le plus probable.
    """
    # Encoder
    encoder_output = transformer.encoder(encoder_input, training=False)
    
    # Initialiser le décodeur avec un token START (index 1)
    decoder_input = tf.ones((tf.shape(encoder_input)[0], 1), dtype=tf.int32)
    
    # Génération
    for _ in range(max_len - 1):
        # Forward pass du décodeur
        from transformer_blocks import create_look_ahead_mask
        
        target_seq_len = tf.shape(decoder_input)[1]
        look_ahead_mask = create_look_ahead_mask(target_seq_len)
        look_ahead_mask = look_ahead_mask[tf.newaxis, tf.newaxis, :, :]
        
        decoder_output = transformer.decoder(
            decoder_input, encoder_output,
            look_ahead_mask=look_ahead_mask,
            training=False
        )
        
        # Logits et prédictions
        logits = transformer.final_layer(decoder_output)
        
        # Prendre le token le plus probable pour la dernière position
        last_token_logits = logits[:, -1:, :]  # (batch_size, 1, vocab_size)
        last_token_probs = tf.nn.softmax(last_token_logits, axis=-1)
        predicted_token = tf.argmax(last_token_probs, axis=-1)  # (batch_size, 1)
        
        # Ajouter au contexte
        decoder_input = tf.concat([decoder_input, predicted_token], axis=1)
    
    return decoder_input


def beam_search_decode(transformer, encoder_input, max_len, vocab_size, beam_width=3):
    """
    Décodage par recherche en faisceau (beam search).
    
    Explore les top-k hypothèses à chaque étape.
    """
    batch_size = tf.shape(encoder_input)[0]
    
    # Encoder une fois
    encoder_output = transformer.encoder(encoder_input, training=False)
    
    # Répéter pour chaque hypothèse de beam
    encoder_output = tf.repeat(encoder_output, beam_width, axis=0)
    
    # Initialiser les séquences avec le token START
    sequences = tf.ones((batch_size * beam_width, 1), dtype=tf.int32)
    
    # Scores pour chaque hypothèse
    scores = tf.zeros((batch_size * beam_width,))
    
    # Génération
    for step in range(max_len - 1):
        target_seq_len = tf.shape(sequences)[1]
        look_ahead_mask = create_look_ahead_mask(target_seq_len)
        look_ahead_mask = look_ahead_mask[tf.newaxis, tf.newaxis, :, :]
        
        decoder_output = transformer.decoder(
            sequences, encoder_output,
            look_ahead_mask=look_ahead_mask,
            training=False
        )
        
        logits = transformer.final_layer(decoder_output)
        probs = tf.nn.softmax(logits[:, -1:, :], axis=-1)
        
        # Top-k sélection (simplifié pour ce tutoriel)
        top_k_probs, top_k_indices = tf.nn.top_k(probs[..., :], k=beam_width)
        
        # Mettre à jour les séquences avec les meilleurs tokens
        new_token = tf.argmax(top_k_probs, axis=-1)
        sequences = tf.concat([sequences, new_token], axis=1)
    
    return sequences


def predict_and_print(transformer, input_sequence, vocab_size, max_len=20):
    """
    Prédire et afficher les résultats.
    """
    # Input
    input_ids = tf.constant([input_sequence])
    
    # Greedy decoding
    output = greedy_decode(transformer, input_ids, max_len, vocab_size)
    
    print(f"Input:  {input_sequence}")
    print(f"Output: {output[0].numpy()}")
    print()


def evaluate_on_test_set(transformer, test_inputs, test_targets, max_len, vocab_size):
    """
    Évaluer le modèle sur un ensemble de test.
    """
    from training import accuracy_function
    
    correct = 0
    total = 0
    
    for input_ids, target_ids in zip(test_inputs, test_targets):
        # Générer les prédictions
        input_batch = tf.constant([input_ids])
        output = greedy_decode(transformer, input_batch, max_len, vocab_size)
        predicted = output[0, 1:, tf.newaxis]  # Ignorer le token START
        
        # Comparer avec les targets
        target_batch = tf.constant([target_ids])
        accuracy = accuracy_function(target_batch, tf.reshape(predicted, [1, -1, 1]))
        
        correct += float(accuracy)
        total += 1
    
    average_accuracy = correct / total
    return average_accuracy


if __name__ == "__main__":
    print("=" * 60)
    print("INFERENCE: Test du modèle")
    print("=" * 60)
    
    # Charger le modèle entraîné
    print("\nChargement du modèle...")
    
    num_layers = 2
    d_model = 128
    num_heads = 4
    dff = 512
    vocab_size = 50
    
    transformer = Transformer(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        dff=dff,
        input_vocab_size=vocab_size,
        target_vocab_size=vocab_size,
        dropout_rate=0.1
    )
    
    # Créer un dummy input pour initialiser le modèle
    dummy_input = tf.random.uniform((1, 10), maxval=vocab_size, dtype=tf.int32)
    dummy_target = tf.random.uniform((1, 10), maxval=vocab_size, dtype=tf.int32)
    _ = transformer((dummy_input, dummy_target), training=False)
    
    # Charger les poids
    try:
        transformer.load_weights('transformer_weights.h5')
        print("✓ Poids chargés!")
    except:
        print("⚠ Impossible de charger les poids. Utilisez d'abord 06_training.py")
    
    print("\n" + "=" * 60)
    print("Test sur quelques séquences:")
    print("=" * 60)
    
    # Générer quelques séquences de test
    test_inputs = [
        [1, 2, 3, 4, 5, 0, 0, 0, 0, 0],
        [10, 20, 30, 0, 0, 0, 0, 0, 0, 0],
        [5, 4, 3, 2, 1, 0, 0, 0, 0, 0],
    ]
    
    for test_input in test_inputs:
        predict_and_print(transformer, test_input, vocab_size)
    
    print("=" * 60)
    print("✓ Inference réussie!")
