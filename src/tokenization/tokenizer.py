"""
Tokenization avec Byte-Pair Encoding (BPE)

Utilise la librairie `tokenizers` de HuggingFace pour une tokenisation
plus robuste et plus proche des vrais modèles (BERT, GPT, etc.)
"""

import json
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
import tensorflow as tf

# Répertoire pour stocker les tokenizers
WEIGHTS_DIR = Path(__file__).parent.parent.parent / "weights"
WEIGHTS_DIR.mkdir(exist_ok=True)


class BPETokenizer:
    """
    Tokenizer BPE (Byte-Pair Encoding) pour les textes français et anglais.
    """
    
    def __init__(self, vocab_size=1000):
        """
        Initialise un tokenizer BPE.
        
        Args:
            vocab_size: Taille du vocabulaire à construire
        """
        self.vocab_size = vocab_size
        self.tokenizer = None
        self.special_tokens = ["<PAD>", "<START>", "<END>", "<UNK>"]
    
    def train(self, texts, output_path=None):
        """
        Entraîne le tokenizer BPE sur un corpus de textes.
        
        Args:
            texts: Liste de textes pour l'entraînement
            output_path: Chemin pour sauvegarder le tokenizer (optionnel, weights/ par défaut)
        """
        # Par défaut, sauvegarder dans weights/
        if output_path is None:
            output_path = WEIGHTS_DIR / "tokenizer.json"
        else:
            output_path = Path(output_path)
            if output_path.parent == Path(".") or not output_path.parent.is_absolute():
                output_path = WEIGHTS_DIR / output_path.name
        
        print(f"🔧 Entraînement du tokenizer BPE (vocab_size={self.vocab_size})...")
        
        # Créer le tokenizer
        tokenizer = Tokenizer(models.BPE())
        
        # Pré-traitement : split sur les espaces
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        
        # Entraîner
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens,
            min_frequency=2
        )
        
        # Entraîner sur les textes
        tokenizer.train_from_iterator(texts, trainer)
        
        # Ajouter un post-processeur
        tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)
        
        # Sauvegarder
        tokenizer.save(str(output_path))
        self.tokenizer = tokenizer
        
        print(f"✓ Tokenizer sauvegardé: {output_path}")
        print(f"  Vocabulaire: {len(tokenizer.get_vocab())} tokens")
        
        return self
    
    def load(self, path=None):
        """
        Charge un tokenizer sauvegardé.
        
        Args:
            path: Chemin du fichier tokenizer.json (dans weights/ par défaut)
        """
        if path is None:
            path = WEIGHTS_DIR / "tokenizer.json"
        else:
            path = Path(path)
            if path.parent == Path(".") or not path.parent.is_absolute():
                path = WEIGHTS_DIR / path.name
        
        self.tokenizer = Tokenizer.from_file(str(path))
        print(f"✓ Tokenizer chargé: {path}")
        return self
    
    def encode(self, text):
        """
        Encode un texte en tokens.
        
        Args:
            text: Texte à encoder (string)
        
        Returns:
            token_ids: Liste d'IDs de tokens
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained or loaded!")
        
        encoding = self.tokenizer.encode(text)
        return encoding.ids
    
    def decode(self, token_ids):
        """
        Décode des tokens en texte.
        
        Args:
            token_ids: Liste d'IDs de tokens
        
        Returns:
            text: Texte décodé
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained or loaded!")
        
        return self.tokenizer.decode(token_ids)
    
    def get_vocab_size(self):
        """Retourne la taille du vocabulaire."""
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained or loaded!")
        return len(self.tokenizer.get_vocab())
    
    def get_vocab(self):
        """Retourne le vocabulaire complet."""
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained or loaded!")
        return self.tokenizer.get_vocab()


def create_translation_tokenizers(translation_pairs, vocab_size=500):
    """
    Crée deux tokenizers (FR et EN) pour la traduction.
    
    Args:
        translation_pairs: Liste de (fr_text, en_text)
        vocab_size: Taille du vocabulaire
    
    Returns:
        fr_tokenizer, en_tokenizer: Deux BPETokenizer entraînés
    """
    # Extraire les textes
    fr_texts = [fr for fr, _ in translation_pairs]
    en_texts = [en for _, en in translation_pairs]
    
    # Créer et entraîner les tokenizers
    print("\n" + "="*60)
    print("CRÉATION DES TOKENIZERS BPE")
    print("="*60)
    print(f"Sauvegarde dans: {WEIGHTS_DIR}/")
    
    print("\n🇫🇷 Tokenizer Français:")
    fr_tokenizer = BPETokenizer(vocab_size=vocab_size)
    fr_tokenizer.train(fr_texts, output_path="tokenizer_fr.json")
    
    print("\n🇬🇧 Tokenizer Anglais:")
    en_tokenizer = BPETokenizer(vocab_size=vocab_size)
    en_tokenizer.train(en_texts, output_path="tokenizer_en.json")
    
    print("\n" + "="*60)
    print("✓ TOKENIZERS CRÉÉS AVEC SUCCÈS")
    print("="*60)
    
    return fr_tokenizer, en_tokenizer


def tokenize_pair(fr_text, en_text, fr_tokenizer, en_tokenizer, max_len=32):
    """
    Tokenize une paire de phrases (FR, EN) avec padding.
    
    Args:
        fr_text, en_text: Textes à tokenizer
        fr_tokenizer, en_tokenizer: Tokenizers
        max_len: Longueur max (avec padding)
    
    Returns:
        fr_tokens, en_tokens: Listes de tokens padés
    """
    # Tokenizer
    fr_tokens = fr_tokenizer.encode(fr_text)
    en_tokens = [1] + en_tokenizer.encode(en_text) + [2]  # START + tokens + END
    
    # Padding
    fr_tokens = fr_tokens[:max_len-1] + [2]  # Ajouter END
    en_tokens = en_tokens[:max_len]
    
    fr_tokens = fr_tokens + [0] * (max_len - len(fr_tokens))
    en_tokens = en_tokens + [0] * (max_len - len(en_tokens))
    
    return fr_tokens[:max_len], en_tokens[:max_len]


# Test
if __name__ == "__main__":
    from ..tasks.translation_task import TRANSLATION_PAIRS
    
    print("Test de tokenization BPE\n")
    
    # Créer les tokenizers
    fr_tokenizer, en_tokenizer = create_translation_tokenizers(
        TRANSLATION_PAIRS, 
        vocab_size=200
    )
    
    # Test sur une phrase
    test_fr = "je aime le chat"
    test_en = "i love the cat"
    
    print(f"\n📝 Test:")
    print(f"FR: {test_fr}")
    fr_tokens = fr_tokenizer.encode(test_fr)
    print(f"   Tokens: {fr_tokens}")
    print(f"   Decoded: {fr_tokenizer.decode(fr_tokens)}")
    
    print(f"\nEN: {test_en}")
    en_tokens = en_tokenizer.encode(test_en)
    print(f"   Tokens: {en_tokens}")
    print(f"   Decoded: {en_tokenizer.decode(en_tokens)}")
