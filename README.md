# Étiquetage morphosyntaxique du créole haïtien parlé — TALN 2026

Ce dépôt accompagne l'article *« Étiquetage morphosyntaxique de l'oral spontané en
créole haïtien en contexte de faible ressource »* (TALN 2026). Il rassemble le code,
le notebook d'expérimentation et les ressources permettant de reproduire les
expériences décrites dans l'article.

## Contexte

Le travail porte sur l'annotation automatique en parties du discours (POS / UPOS)
de transcriptions de créole haïtien (HC) parlé, à partir d'un échantillon du corpus
**Radio Haïti-Inter (RHI)** enrichi d'annotations POS manuelles, distribué dans des
formats standards (CoNLL-U, ELAN).

La chaîne de traitement repose sur :

1. un modèle de langue adapté au domaine du HC parlé, obtenu par **pré-entraînement
   continué de XLM-RoBERTa-large** —
   [`Rziane/xlmr-large-kreyol-RHI`](https://huggingface.co/Rziane/xlmr-large-kreyol-RHI) ;
2. un **tagger POS spécialisé** pour l'oral spontané en HC, fine-tuné sur ce modèle —
   [`Rziane/xlmr-large-kreyol-RHI-pos`](https://huggingface.co/Rziane/xlmr-large-kreyol-RHI-pos).

Sur le plan méthodologique, le dépôt couvre une stratégie d'**apprentissage actif**
pour l'étiquetage POS en faible ressource, ainsi qu'une analyse des **scores de
confiance** du modèle et de leur pertinence pour la construction et l'exploitation
de ressources annotées.

## Contenu du dépôt

```
code/
  transformers_tagger.py          Tagger POS (entraînement + inférence) — XLM-R token classification
  transformer_tagger_confscore.py Variante du tagger exposant les scores de confiance par token
  autoPOS_pipe.py                 Pipeline d'annotation automatique EAF → CoNLL-U → POS → EAF
  eaf2conllu.py                   Conversion ELAN (.eaf) ↔ CoNLL-U
  encoding_dsv32.py               Utilitaires d'encodage des données
  sync_gtransUPOS2eaf.py          Synchronisation des annotations UPOS vers ELAN
  run_experiment.py               Lancement d'une expérience d'entraînement/évaluation
  run_crossvalidation_expe.py     Validation croisée des expériences
  UPOS_elan.ecv                   Vocabulaire contrôlé ELAN pour les tags UPOS
notebooks/
  TALN_26_expe.ipynb              Notebook complet des expériences de l'article
```

## Modèle de tagging

Le tagger POS publié est un `XLMRobertaForTokenClassification` (XLM-RoBERTa-large,
24 couches) fine-tuné sur les annotations POS manuelles du corpus RHI, à partir du
modèle de langue adapté au domaine. Il prédit les 14 catégories UPOS suivantes :

`ADJ, ADP, ADV, AUX, CCONJ, DET, INTJ, NOUN, NUM, PRON, PROPN, SCONJ, VERB, X`

Exactitude (accuracy) globale sur le jeu de validation : **93,9 %**.

### Utilisation rapide

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

model_id = "Rziane/xlmr-large-kreyol-RHI-pos"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForTokenClassification.from_pretrained(model_id)
model.eval()

tokens = ["Mwen", "renmen", "lang", "kreyòl", "la"]
enc = tokenizer(tokens, is_split_into_words=True, return_tensors="pt")
with torch.no_grad():
    logits = model(**enc).logits
preds = logits.argmax(-1)[0]

word_ids = enc.word_ids()
seen = set()
for tok_idx, wid in enumerate(word_ids):
    if wid is not None and wid not in seen:
        seen.add(wid)
        print(tokens[wid], "->", model.config.id2label[preds[tok_idx].item()])
```

Pour taguer un fichier CoNLL-U complet, utiliser la classe `POSTagger` de
[`code/transformers_tagger.py`](code/transformers_tagger.py).

## Installation

```bash
pip install -r requirements.txt
```

## Citation

Le modèle de langue de base est décrit dans :

```bibtex
@inproceedings{conneau_unsupervised_2020,
  title     = {Unsupervised Cross-lingual Representation Learning at Scale},
  author    = {Conneau, Alexis and others},
  booktitle = {Proceedings of ACL},
  year      = {2020}
}
```
