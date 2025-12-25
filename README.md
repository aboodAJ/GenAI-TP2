# Image Captioning avec Attention

## Introduction

Ce rapport présente mon travail sur le TP "Image Captioning avec RNN et Attention sur ResNet". L'objectif était de créer un modèle capable de générer une description textuelle à partir d'une image.

## Architecture du Modèle

J'ai implémenté une architecture Encodeur-Décodeur avec un mécanisme d'Attention :

1.  **Encodeur (ResNet50)** :
    *   J'ai utilisé un ResNet50 pré-entraîné sur ImageNet.
    *   J'ai retiré les deux dernières couches (pooling et FC) pour récupérer les cartes de caractéristiques (features) de dimension `(Batch, 2048, 7, 7)`.
    *   Ces features sont aplaties en `(Batch, 49, 2048)` pour permettre au mécanisme d'attention de se focaliser sur différentes parties de l'image (49 zones).
    *   Les poids du ResNet sont gelés (`requires_grad=False`) pour ne pas détériorer les features apprises lors de l'entraînement du décodeur.

2.  **Mécanisme d'Attention** :
    *   J'ai implémenté un module d'attention personnalisé.
    *   À chaque pas de temps, il calcule un score d'importance pour chaque zone de l'image en fonction de l'état caché actuel du LSTM.
    *   Formule utilisée : `Context = sum(Softmax(Score) * Features)`.
    *   Ce contexte est concaténé avec l'embedding du mot courant pour nourrir le LSTM.

3.  **Décodeur (LSTM)** :
    *   J'ai créé une classe `LSTMWithAttention` qui intègre le calcul d'attention à l'intérieur de la cellule LSTM.
    *   Contrairement à un LSTM standard, il prend en entrée la concaténation de l'embedding du mot, de l'état caché précédent, et du vecteur de contexte (attention).
    *   Il prédit le mot suivant dans la séquence.

## Prétraitement des Données

*   **Dataset** : Flickr30k.
*   **Images** : Redimensionnées à `(224, 224)` et normalisées (moyenne/écart-type ImageNet).
*   **Texte** : J'ai utilisé des embeddings Word2Vec pré-entraînés (GoogleNews) pour initialiser la couche d'embedding, comme suggéré, afin d'accélérer la convergence. Les mots inconnus ou spéciaux (`<start>`, `<end>`) sont initialisés aléatoirement ou à zéro.
*   **Tokenisation** : Les phrases sont converties en indices, avec padding pour uniformiser la taille des batchs.

## Implémentation et Structure

J'ai structuré le projet pour qu'il soit modulaire :

*   `src/model.py` : Contient les classes `EncoderCNN`, `Attention`, `LSTMWithAttention` et `ImageCaptioningModel`.
*   `src/data_loader.py` : Gère le chargement du dataset Flickr30k et la création des DataLoaders.
*   `src/train.py` : Contient la boucle d'entraînement, la validation, et le logging TensorBoard.
*   `src/utils.py` : Fonctions utilitaires pour Word2Vec et la tokenisation.
*   `notebooks/TP_Attention.ipynb` : Notebook Jupyter qui orchestre le tout, lance l'entraînement et affiche des exemples de génération.

## Entraînement

*   **Loss** : CrossEntropyLoss.
*   **Optimiseur** : Adam avec un learning rate de 0.001.
*   **Scheduler** : StepLR pour réduire le learning rate progressivement.
*   **TensorBoard** : Utilisé pour suivre la courbe de perte en temps réel.

## Utilisation et Inférence

Le notebook inclut des sections dédiées pour :

1.  **Exporter le modèle** : Sauvegarde des poids (`state_dict`) et de la configuration (vocabulaire, dimensions) dans un fichier `.pth`.
2.  **Inférence** : Chargement du modèle sauvegardé et génération de légende sur une image de test arbitraire.

Le modèle est capable de générer des légendes mot par mot en utilisant le contexte visuel dynamique fourni par l'attention.
