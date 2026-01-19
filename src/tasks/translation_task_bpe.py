"""
Mini Translation Task - Français → Anglais
Avec Byte-Pair Encoding (BPE) Tokenization

Version améliorée utilisant des tokenizers BPE réels
au lieu de vocabulaires fixes.
"""

import tensorflow as tf
import numpy as np
from pathlib import Path
from ..models import Transformer
from ..tokenization import BPETokenizer, create_translation_tokenizers
from ..utils import loss_function, accuracy_function
from ..tasks.translation_task import TRANSLATION_PAIRS, PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN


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
# TRAINING STEP (customisé pour la traduction)
# ============================================================

def train_step(model, inputs, targets, optimizer):
    """
    Une étape d'entraînement customisée pour la traduction.
    Gère le decoder_input (sans le dernier token) et les labels (sans le premier token).
    """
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
    print("ENTRAINEMENT: Mini-Traduction FR -> EN (avec BPE)")
    print("=" * 60)
    
    # Créer le modèle
    print("\nCreation du modele...")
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
    
    # Sauvegarder dans weights/
    from pathlib import Path
    weights_dir = Path(__file__).parent.parent.parent / "weights"
    weights_dir.mkdir(exist_ok=True)
    weights_path = weights_dir / "translation_weights_bpe.weights.h5"
    
    transformer.save_weights(str(weights_path))
    print(f"Poids sauvegardés: {weights_path}")
    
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
    from ..models.transformer_blocks import create_look_ahead_mask
    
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

def load_or_create_tokenizers(vocab_size=300):
    """
    Charge les tokenizers existants ou les crée s'ils n'existent pas.
    
    Returns:
        fr_tokenizer, en_tokenizer, vocab_fr_size, vocab_en_size
    """
    from pathlib import Path
    
    weights_dir = Path(__file__).parent.parent.parent / "weights"
    fr_path = weights_dir / "tokenizer_fr.json"
    en_path = weights_dir / "tokenizer_en.json"
    
    # Charger si existants
    if fr_path.exists() and en_path.exists():
        print("Tokenizers trouvés dans weights/")
        fr_tokenizer = BPETokenizer()
        fr_tokenizer.load(str(fr_path))
        
        en_tokenizer = BPETokenizer()
        en_tokenizer.load(str(en_path))
    else:
        print("Tokenizers non trouvés, création en cours...")
        fr_tokenizer, en_tokenizer = create_translation_tokenizers(
            TRANSLATION_PAIRS,
            vocab_size=vocab_size
        )
    
    return fr_tokenizer, en_tokenizer, fr_tokenizer.get_vocab_size(), en_tokenizer.get_vocab_size()


def main(epochs=50, vocab_size=300):
    """
    Fonction principale pour entraîner le modèle de traduction.
    
    Args:
        epochs: Nombre d'epochs d'entraînement
        vocab_size: Taille du vocabulaire BPE
    """
    print("TEST: Translation Task avec BPE Tokenization\n")
    
    # Créer/charger les tokenizers
    fr_tokenizer, en_tokenizer, vocab_fr, vocab_en = load_or_create_tokenizers(vocab_size)
    
    print(f"\nTokenizers chargés/créés")
    print(f"  FR vocab size: {vocab_fr}")
    print(f"  EN vocab size: {vocab_en}")
    
    # Entraîner le modèle
    transformer, history = train_translation_model(
        fr_tokenizer, en_tokenizer,
        num_epochs=epochs,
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
        print(f"\nfr {fr_sent}")
        print(f"en {en_trans}")
    
    print("\nTest terminé!")


if __name__ == "__main__":
    main(epochs=100, vocab_size=300)
