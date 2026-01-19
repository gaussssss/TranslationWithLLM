# Transformer From Scratch - Educational Implementation

Un projet éducatif pour comprendre l'architecture Transformer du papier "Attention is All You Need" (Vaswani et al., 2017) en l'implémentant from scratch avec TensorFlow.

## Structure du projet

```
├── 01_attention.py          # Implémentation du mécanisme d'attention
├── 02_multi_head_attention.py # Multi-Head Attention
├── 03_positional_encoding.py  # Positional Encoding
├── 04_transformer_blocks.py   # Encoder et Decoder blocks
├── 05_transformer.py          # Transformer complet
├── 06_training.py             # Script d'entraînement
├── 07_inference.py            # Exemple d'inférence
└── notebook_exploration.ipynb # Notebook interactif
```

## Intégrales
$$\int_{0}^{\infty} e^{-x^2} dx = \frac{\sqrt{\pi}}{2}$$


## Installation

```bash
pip install -r requirements.txt
```

## Comment suivre le projet

1. **01_attention.py** : Comprendre les maths de l'attention et le "Scaled Dot-Product"
2. **02_multi_head_attention.py** : Voir comment combiner plusieurs "têtes"
3. **03_positional_encoding.py** : Ajouter l'information de position
4. **04_transformer_blocks.py** : Assembler attention + feedforward
5. **05_transformer.py** : Le Transformer complet (Encoder + Decoder)
6. **06_training.py** : Entraîner sur une tâche simple (copie de séquence)
7. **07_inference.py** : Tester le modèle
8. **notebook_exploration.ipynb** : Visualisations et expérimentations

## Tâche pédagogique

On commencera par une tâche très simple : **apprendre à copier une séquence d'entiers**.

Exemple :
- Input: `[3, 1, 4, 1, 5]`
- Output: `[3, 1, 4, 1, 5]`

Cette tâche simple permet de vérifier que chaque composant fonctionne correctement avant de passer à des tâches plus complexes.

## Concepts clés explorés

- Scaled Dot-Product Attention
- Multi-Head Attention
- Positional Encoding (sinusöıdal)
- Encoder Stack
- Decoder Stack (avec Masked Attention)
- Training & Inference

## Exécution

```bash
# Entraîner le modèle
python 06_training.py

# Tester le modèle
python 07_inference.py
```

Bon apprentissage ! 🚀
