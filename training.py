"""
06 - Training

Entraîner le Transformer sur une tâche simple : copier une séquence.

Tâche : 
- Input: [3, 1, 4, 1, 5, 9, 2, 6]
- Output: [3, 1, 4, 1, 5, 9, 2, 6]

C'est une tâche très simple qui permet de vérifier que le modèle
peut apprendre les dépendances basiques.
"""

import tensorflow as tf
import numpy as np
from transformer import Transformer


# Génération de données
def generate_copy_task_data(num_samples, seq_len, vocab_size):
    """
    Génère des données pour la tâche de copie.
    
    Returns:
        inputs: (num_samples, seq_len)
        targets: (num_samples, seq_len)
    """
    # Générer les inputs aléatoires
    inputs = tf.random.uniform(
        (num_samples, seq_len),
        minval=1,  # 0 est réservé pour le padding
        maxval=vocab_size,
        dtype=tf.int32
    )
    
    # Pour la tâche de copie, les targets sont identiques aux inputs
    targets = inputs
    
    return inputs, targets


# Fonction de perte
def loss_function(y_true, y_pred):
    """
    Categorical crossentropy avec masquage du padding.
    """
    # Créer un masque pour ignorer les tokens padding
    mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
    
    # Calculer la perte
    loss = tf.keras.losses.sparse_categorical_crossentropy(
        y_true, y_pred, from_logits=True
    )
    
    # Appliquer le masque
    loss *= mask
    
    return tf.reduce_mean(loss)


# Métrique
def accuracy_function(y_true, y_pred):
    """
    Accuracy avec masquage du padding.
    """
    # Créer un masque
    mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
    
    # Prédictions
    predictions = tf.argmax(y_pred, axis=-1)
    predictions = tf.cast(predictions, tf.int32)
    
    # Accuracy
    correct = tf.cast(tf.equal(y_true, predictions), tf.float32)
    correct *= mask
    
    return tf.reduce_sum(correct) / tf.reduce_sum(mask)


# Custom training step
@tf.function
def train_step(model, inputs, targets, optimizer):
    """
    Une étape d'entraînement.
    """
    with tf.GradientTape() as tape:
        logits = model((inputs, targets), training=True)
        loss = loss_function(targets, logits)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    accuracy = accuracy_function(targets, logits)
    
    return loss, accuracy


def train():
    """
    Entraîne le modèle sur la tâche de copie.
    """
    
    # Paramètres
    num_layers = 2
    d_model = 128
    num_heads = 4
    dff = 512
    vocab_size = 50
    
    seq_len = 10
    batch_size = 32
    num_epochs = 20
    learning_rate = 0.001
    
    # Créer le modèle
    print("Création du modèle...")
    transformer = Transformer(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        dff=dff,
        input_vocab_size=vocab_size,
        target_vocab_size=vocab_size,
        dropout_rate=0.1
    )
    
    print(f"Paramètres du modèle:")
    print(f"  - Nombre de couches: {num_layers}")
    print(f"  - Dimension: {d_model}")
    print(f"  - Heads: {num_heads}")
    print(f"  - FFN: {dff}")
    print(f"  - Taille vocab: {vocab_size}")
    
    # Optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    # Générer les données d'entraînement
    print(f"\nGénération des données...")
    train_inputs, train_targets = generate_copy_task_data(1000, seq_len, vocab_size)
    
    # Dataset
    train_dataset = tf.data.Dataset.from_tensor_slices((train_inputs, train_targets))
    train_dataset = train_dataset.shuffle(1000).batch(batch_size)
    
    # Entraînement
    print(f"\nEntraînement sur {num_epochs} epochs...")
    print("=" * 60)
    
    history = {
        'loss': [],
        'accuracy': []
    }
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        epoch_accuracy = 0
        num_batches = 0
        
        for batch_inputs, batch_targets in train_dataset:
            loss, accuracy = train_step(transformer, batch_inputs, batch_targets, optimizer)
            epoch_loss += loss
            epoch_accuracy += accuracy
            num_batches += 1
        
        epoch_loss /= num_batches
        epoch_accuracy /= num_batches
        
        history['loss'].append(float(epoch_loss))
        history['accuracy'].append(float(epoch_accuracy))
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:2d}/{num_epochs} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.4f}")
    
    print("=" * 60)
    print("Entraînement terminé!")
    
    # Sauvegarder le modèle
    transformer.save_weights('transformer_weights.h5')
    print("Poids sauvegardés dans 'transformer_weights.h5'")
    
    return transformer, history


if __name__ == "__main__":
    print("=" * 60)
    print("ENTRAÎNEMENT: Tâche de copie de séquence")
    print("=" * 60)
    
    transformer, history = train()
    
    # Afficher les résultats finaux
    print(f"\nRésultats finaux:")
    print(f"  Loss finale: {history['loss'][-1]:.4f}")
    print(f"  Accuracy finale: {history['accuracy'][-1]:.4f}")
    
    print("\n✓ Entraînement réussi!")
