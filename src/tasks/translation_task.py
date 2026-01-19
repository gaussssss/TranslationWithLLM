# ============================================================
# VOCABULAIRE
# ============================================================

# Tokens spéciaux
PAD_TOKEN = 0
START_TOKEN = 1
END_TOKEN = 2
UNK_TOKEN = 3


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
