"""
Mini Translation Task - Français → Anglais
Avec Byte-Pair Encoding (BPE) Tokenization

Version améliorée utilisant des tokenizers BPE réels
au lieu de vocabulaires fixes.
"""

import tensorflow as tf
import numpy as np
from transformer import Transformer
from tokenization import BPETokenizer, create_translation_tokenizers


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
    ("tu manges le chat", "you eat the cat"),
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

# Tokens spéciaux
PAD_TOKEN = 0
START_TOKEN = 1
END_TOKEN = 2
UNK_TOKEN = 3


# ============================================================
# TOKENIZERS BPE
# ============================================================

def create_tokenizers(vocab_size=300):
    """
    Crée les tokenizers BPE pour FR et EN.
    
    Returns:
        fr_tokenizer, en_tokenizer, vocab_fr_size, vocab_en_size
    """
    fr_tokenizer, en_tokenizer = create_translation_tokenizers(
        TRANSLATION_PAIRS,
        vocab_size=vocab_size
    )
    
    vocab_fr_size = fr_tokenizer.get_vocab_size()
    vocab_en_size = en_tokenizer.get_vocab_size()
    
    return fr_tokenizer, en_tokenizer, vocab_fr_size, vocab_en_size


# ============================================================
# TOKENIZATION FUNCTIONS
# ============================================================

def tokenize(text, tokenizer):
    """
    Tokenize un texte avec le tokenizer BPE.
    
    Args:
        text: Texte à tokenizer
        tokenizer: BPETokenizer
    
    Returns:
        token_ids: Liste d'IDs de tokens
    """
    return tokenizer.encode(text)


def detokenize(token_ids, tokenizer):
    """
    Décode des tokens en texte.
    
    Args:
        token_ids: Liste d'IDs de tokens
        tokenizer: BPETokenizer
    
    Returns:
        text: Texte décodé
    """
    return tokenizer.decode(token_ids)


# ============================================================
# DATASET PREPARATION
# ============================================================

def prepare_dataset(fr_tokenizer, en_tokenizer, max_len=32):
    """
    Prépare le dataset de traduction.
    
    Returns:
        inputs: (num_samples, max_len) - phrases françaises tokenisées
        targets: (num_samples, max_len) - phrases anglaises (avec START)
    """
    inputs = []
    targets = []
    
    for fr_sentence, en_sentence in TRANSLATION_PAIRS:
        # Tokenizer avec BPE
        fr_tokens = tokenize(fr_sentence, fr_tokenizer) + [END_TOKEN]
        en_tokens = [START_TOKEN] + tokenize(en_sentence, en_tokenizer) + [END_TOKEN]
        
        # Padding
        fr_tokens = fr_tokens[:max_len] + [PAD_TOKEN] * (max_len - len(fr_tokens))
        en_tokens = en_tokens[:max_len] + [PAD_TOKEN] * (max_len - len(en_tokens))
        
        inputs.append(fr_tokens[:max_len])
        targets.append(en_tokens[:max_len])
    
    return tf.constant(inputs, dtype=tf.int32), tf.constant(targets, dtype=tf.int32)


# ============================================================
# LOSS & ACCURACY FUNCTIONS
# ============================================================

def loss_function(y_true, y_pred):
    """Categorical crossentropy avec masquage du padding."""
    mask = tf.cast(tf.not_equal(y_true, PAD_TOKEN), tf.float32)
    loss = tf.keras.losses.sparse_categorical_crossentropy(
        y_true, y_pred, from_logits=True
    )
    loss *= mask
    return tf.reduce_sum(loss) / tf.reduce_sum(mask)


def accuracy_function(y_true, y_pred):
    """Accuracy avec masquage du padding."""
    mask = tf.cast(tf.not_equal(y_true, PAD_TOKEN), tf.float32)
    predictions = tf.argmax(y_pred, axis=-1)
    predictions = tf.cast(predictions, tf.int32)
    correct = tf.cast(tf.equal(y_true, predictions), tf.float32)
    correct *= mask
    return tf.reduce_sum(correct) / tf.reduce_sum(mask)


def train_step(model, inputs, targets, optimizer):
    """Une étape d'entraînement."""
    # Les targets pour le décodeur (sans le dernier token)
    decoder_input = targets[:, :-1]
    # Les labels (sans le premier token START)
    labels = targets[:, 1:]
    
    with tf.GradientTape() as tape:
        # Appeler le modèle directement avec inputs et decoder_input
        logits = model((inputs, decoder_input), training=True)
        loss = loss_function(labels, logits)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    accuracy = accuracy_function(labels, logits)
    return loss, accuracy


# ============================================================
# TRAINING
# ============================================================

def train_translation_model(fr_tokenizer, en_tokenizer, num_epochs=100, learning_rate=0.001):
    """
    Entraîne le modèle sur la tâche de traduction.
    """
    # Paramètres
    num_layers = 2
    d_model = 64
    num_heads = 4
    dff = 256
    dropout_rate = 0.1
    max_len = 32
    
    input_vocab_size = fr_tokenizer.get_vocab_size()
    target_vocab_size = en_tokenizer.get_vocab_size()
    
    print("=" * 60)
    print("ENTRAÎNEMENT: Mini-Traduction FR → EN (avec BPE)")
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
    print(f"  - d_model: {d_model}, heads: {num_heads}, FFN: {dff}")
    
    # Préparer les données
    inputs, targets = prepare_dataset(fr_tokenizer, en_tokenizer, max_len)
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
    transformer.save_weights('translation_weights_bpe.weights.h5')
    print("Poids sauvegardés: translation_weights_bpe.weights.h5")
    
    return transformer, history


# ============================================================
# INFERENCE
# ============================================================

def translate(transformer, french_sentence, fr_tokenizer, en_tokenizer, max_len=32):
    """
    Traduit une phrase française en anglais.
    
    Args:
        transformer: Le modèle entraîné
        french_sentence: Phrase française (string)
        fr_tokenizer, en_tokenizer: Les tokenizers BPE
        max_len: Longueur max de la sortie
    
    Returns:
        english_sentence: Traduction anglaise (string)
    """
    from transformer_blocks import create_look_ahead_mask
    
    # Tokenizer l'input
    input_tokens = tokenize(french_sentence, fr_tokenizer) + [END_TOKEN]
    input_tokens = input_tokens[:max_len] + [PAD_TOKEN] * (max_len - len(input_tokens))
    input_ids = tf.constant([input_tokens], dtype=tf.int32)
    
    # Encoder
    encoder_output = transformer.encoder(input_ids, training=False)
    
    # Décoder token par token
    decoder_input = tf.constant([[START_TOKEN]], dtype=tf.int32)
    decoded_tokens = []
    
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
        predicted_token = predicted.numpy()[0, 0]
        
        decoded_tokens.append(predicted_token)
        
        # Stop si END token
        if predicted_token == END_TOKEN:
            break
        
        decoder_input = tf.concat([decoder_input, predicted], axis=1)
    
    # Détokenizer
    english_sentence = detokenize(decoded_tokens, en_tokenizer)
    
    return english_sentence


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":
    print("TEST: Translation Task avec BPE Tokenization\n")
    
    # Créer les tokenizers
    fr_tokenizer, en_tokenizer, vocab_fr, vocab_en = create_tokenizers(vocab_size=300)
    
    print(f"\n✓ Tokenizers créés")
    print(f"  FR vocab size: {vocab_fr}")
    print(f"  EN vocab size: {vocab_en}")
    
    # Entraîner le modèle
    transformer, history = train_translation_model(
        fr_tokenizer, en_tokenizer,
        num_epochs=150,
        learning_rate=0.001
    )
    
    # Tester
    print("\n" + "="*60)
    print("TESTS DE TRADUCTION")
    print("="*60)
    
    test_sentences = [
        "je aime le chat",
        "tu veux un café",
        "elle est ici",
        "le chat aime le café",
    ]
    
    for fr_sent in test_sentences:
        en_trans = translate(transformer, fr_sent, fr_tokenizer, en_tokenizer)
        print(f"\n🇫🇷 {fr_sent}")
        print(f"🇬🇧 {en_trans}")
    
    print("\n✓ Test terminé!")
