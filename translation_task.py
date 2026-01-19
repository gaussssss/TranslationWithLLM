"""
Mini Translation Task - Français → Anglais

Une tâche de traduction simple avec un vocabulaire limité
pour mieux comprendre le Transformer en action.
"""

import tensorflow as tf
import numpy as np
from transformer import Transformer
from training import loss_function, accuracy_function, train_step


# ============================================================
# VOCABULAIRE
# ============================================================

# Tokens spéciaux
PAD_TOKEN = 0
START_TOKEN = 1
END_TOKEN = 2

# Vocabulaire français (source)
FR_VOCAB = {
    '<PAD>': 0, '<START>': 1, '<END>': 2,
    'je': 3, 'tu': 4, 'il': 5, 'elle': 6, 'nous': 7,
    'suis': 8, 'es': 9, 'est': 10, 'sommes': 11,
    'mange': 12, 'manges': 13, 'mangeons': 14,
    'aime': 15, 'aimes': 16, 'aimons': 17,
    'veux': 18, 'veut': 19, 'voulons': 20,
    'un': 21, 'une': 22, 'le': 23, 'la': 24, 'les': 25,
    'chat': 26, 'chien': 27, 'pomme': 28, 'café': 29, 'eau': 30,
    'grand': 31, 'petit': 32, 'bon': 33, 'mauvais': 34,
    'ici': 35, 'maintenant': 36,
    'et': 37, 'ou': 38,
}

# Vocabulaire anglais (cible)
EN_VOCAB = {
    '<PAD>': 0, '<START>': 1, '<END>': 2,
    'i': 3, 'you': 4, 'he': 5, 'she': 6, 'we': 7,
    'am': 8, 'are': 9, 'is': 10,
    'eat': 11, 'eats': 12,
    'love': 13, 'loves': 14,
    'want': 15, 'wants': 16,
    'a': 17, 'the': 18,
    'cat': 19, 'dog': 20, 'apple': 21, 'coffee': 22, 'water': 23,
    'big': 24, 'small': 25, 'good': 26, 'bad': 27,
    'here': 28, 'now': 29,
    'and': 30, 'or': 31,
}

# Vocabulaires inversés (pour décoder)
FR_VOCAB_INV = {v: k for k, v in FR_VOCAB.items()}
EN_VOCAB_INV = {v: k for k, v in EN_VOCAB.items()}


# ============================================================
# DATASET DE TRADUCTION
# ============================================================

# Paires de phrases (français, anglais)
TRANSLATION_PAIRS = [
    # Phrases simples avec "être"
    ("je suis ici", "i am here"),
    ("tu es grand", "you are big"),
    ("il est petit", "he is small"),
    ("elle est ici", "she is here"),
    ("nous sommes ici", "we are here"),
    
    # Phrases avec "manger"
    ("je mange une pomme", "i eat a apple"),
    ("tu manges le chat", "you eat the cat"),  # Phrase bizarre mais grammaticale!
    ("il mange un café", "he eats a coffee"),
    ("elle mange une pomme", "she eats a apple"),
    
    # Phrases avec "aimer"
    ("je aime le chat", "i love the cat"),
    ("tu aimes le chien", "you love the dog"),
    ("il aime le café", "he loves the coffee"),
    ("elle aime la pomme", "she loves the apple"),
    ("nous aimons le chat", "we love the cat"),
    
    # Phrases avec "vouloir"
    ("je veux un café", "i want a coffee"),
    ("tu veux une pomme", "you want a apple"),
    ("il veut le chat", "he wants the cat"),
    ("elle veut un chien", "she wants a dog"),
    ("nous voulons le café", "we want the coffee"),
    
    # Phrases avec adjectifs
    ("le chat est grand", "the cat is big"),
    ("le chien est petit", "the dog is small"),
    ("le café est bon", "the coffee is good"),
    ("la pomme est mauvais", "the apple is bad"),
    
    # Phrases un peu plus longues
    ("je aime le grand chat", "i love the big cat"),
    ("elle veut un bon café", "she wants a good coffee"),
    ("nous mangeons une pomme ici", "we eat a apple here"),
    ("tu aimes le petit chien", "you love the small dog"),
    
    # Avec "et" / "ou"
    ("je aime le chat et le chien", "i love the cat and the dog"),
    ("tu veux café ou eau", "you want coffee or water"),
]


def tokenize(sentence, vocab):
    """Convertit une phrase en liste de tokens."""
    tokens = sentence.lower().split()
    return [vocab.get(t, 0) for t in tokens]


def detokenize(token_ids, vocab_inv):
    """Convertit une liste de tokens en phrase."""
    tokens = [vocab_inv.get(t, '<UNK>') for t in token_ids]
    # Filtrer les tokens spéciaux
    tokens = [t for t in tokens if t not in ['<PAD>', '<START>', '<END>', '<UNK>']]
    return ' '.join(tokens)


def prepare_dataset(max_len=12):
    """
    Prépare le dataset de traduction.
    
    Returns:
        inputs: (num_samples, max_len) - phrases françaises
        targets: (num_samples, max_len) - phrases anglaises (avec START au début)
    """
    inputs = []
    targets = []
    
    for fr_sentence, en_sentence in TRANSLATION_PAIRS:
        # Tokenizer
        fr_tokens = tokenize(fr_sentence, FR_VOCAB) + [END_TOKEN]
        en_tokens = [START_TOKEN] + tokenize(en_sentence, EN_VOCAB) + [END_TOKEN]
        
        # Padding
        fr_tokens = fr_tokens[:max_len] + [PAD_TOKEN] * (max_len - len(fr_tokens))
        en_tokens = en_tokens[:max_len] + [PAD_TOKEN] * (max_len - len(en_tokens))
        
        inputs.append(fr_tokens)
        targets.append(en_tokens)
    
    return tf.constant(inputs, dtype=tf.int32), tf.constant(targets, dtype=tf.int32)


# ============================================================
# TRAINING
# ============================================================


def train_translation_model(num_epochs=100, learning_rate=0.001):
    """
    Entraîne le modèle sur la tâche de traduction.
    """
    # Paramètres
    num_layers = 2
    d_model = 64
    num_heads = 4
    dff = 256
    dropout_rate = 0.1
    max_len = 12
    
    input_vocab_size = len(FR_VOCAB)
    target_vocab_size = len(EN_VOCAB)
    
    print("=" * 60)
    print("ENTRAÎNEMENT: Mini-Traduction FR → EN")
    print("=" * 60)
    
    # Créer le modèle
    print("\nCréation du modèle...")
    transformer = Transformer(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        dff=dff,
        input_vocab_size=input_vocab_size,
        target_vocab_size=target_vocab_size,
        dropout_rate=dropout_rate
    )
    
    print(f"Paramètres:")
    print(f"  - Vocab français: {input_vocab_size} tokens")
    print(f"  - Vocab anglais: {target_vocab_size} tokens")
    print(f"  - Paires d'entraînement: {len(TRANSLATION_PAIRS)}")
    
    # Préparer les données
    inputs, targets = prepare_dataset(max_len)
    print(f"  - Inputs shape: {inputs.shape}")
    print(f"  - Targets shape: {targets.shape}")
    
    # Optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    # Entraînement
    print(f"\nEntraînement sur {num_epochs} epochs...")
    print("-" * 60)
    
    history = {'loss': [], 'accuracy': []}
    
    for epoch in range(num_epochs):
        loss, accuracy = train_step(transformer, inputs, targets, optimizer)
        
        history['loss'].append(float(loss))
        history['accuracy'].append(float(accuracy))
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | Loss: {loss:.4f} | Accuracy: {accuracy:.4f}")
    
    print("-" * 60)
    print("Entraînement terminé!")
    
    # Sauvegarder
    transformer.save_weights('translation.weights.h5')
    print("Poids sauvegardés: translation.weights.h5")
    
    return transformer, history


# ============================================================
# INFERENCE
# ============================================================

def translate(transformer, french_sentence, max_len=12):
    """
    Traduit une phrase française en anglais.
    
    Args:
        transformer: Le modèle entraîné
        french_sentence: Phrase française (string)
        max_len: Longueur max de la sortie
    
    Returns:
        english_sentence: Traduction anglaise (string)
    """
    # Tokenizer l'input
    input_tokens = tokenize(french_sentence, FR_VOCAB) + [END_TOKEN]
    input_tokens = input_tokens[:max_len] + [PAD_TOKEN] * (max_len - len(input_tokens))
    input_ids = tf.constant([input_tokens], dtype=tf.int32)
    
    # Encoder
    encoder_output = transformer.encoder(input_ids, training=False)
    
    # Décoder token par token
    decoder_input = tf.constant([[START_TOKEN]], dtype=tf.int32)
    
    from transformer_blocks import create_look_ahead_mask
    
    for _ in range(max_len - 1):
        target_seq_len = tf.shape(decoder_input)[1]
        look_ahead_mask = create_look_ahead_mask(target_seq_len)
        look_ahead_mask = look_ahead_mask[tf.newaxis, tf.newaxis, :, :]
        
        decoder_output = transformer.decoder(
            decoder_input, encoder_output,
            look_ahead_mask=look_ahead_mask,
            training=False
        )
        
        logits = transformer.final_layer(decoder_output)
        predicted = tf.argmax(logits[:, -1:, :], axis=-1, output_type=tf.int32)
        
        # Stop si END token
        if predicted.numpy()[0, 0] == END_TOKEN:
            break
        
        decoder_input = tf.concat([decoder_input, predicted], axis=1)
    
    # Détokenizer
    output_tokens = decoder_input.numpy()[0].tolist()
    english_sentence = detokenize(output_tokens, EN_VOCAB_INV)
    
    return english_sentence


def test_translation(transformer):
    """
    Teste le modèle sur quelques phrases.
    """
    print("\n" + "=" * 60)
    print("TEST DE TRADUCTION")
    print("=" * 60)
    
    test_sentences = [
        "je aime le chat",
        "tu veux un café",
        "elle mange une pomme",
        "nous sommes ici",
        "le chien est grand",
        "il veut le café",
    ]
    
    for fr_sentence in test_sentences:
        en_translation = translate(transformer, fr_sentence)
        print(f"FR: {fr_sentence}")
        print(f"EN: {en_translation}")
        print()
    
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    # Entraîner
    transformer, history = train_translation_model(num_epochs=100, learning_rate=0.001)
    
    # Tester
    test_translation(transformer)
    
    print("\n✓ Mini-traduction terminée!")
