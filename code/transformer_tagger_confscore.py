import argparse
import logging
import sys
import os
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback
)
from datasets import Dataset
import numpy as np
from collections import Counter
import conllu
from sklearn.metrics import accuracy_score
import torch
import torch.nn.functional as F
import gc
import json
from datetime import datetime

# Désactiver le warning de tokenizers
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class POSTagger:
    def __init__(self, model_name_or_path):
        """Initialise le tagger avec un modèle pré-entraîné"""
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name_or_path)
        self.model.eval()
        
    def setup_logging(self):
        """Configuration de la journalisation simple"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(sys.stdout)]
        )
        self.logger = logging.getLogger('POSTagger')

    def _compute_confidence_scores(self, logits):
        """
        Calcule les scores de confiance basés sur l'entropie des logits
        Considère TOUS les tags possibles pour une mesure complète
        """
        # Appliquer softmax pour obtenir les probabilités pour TOUS les tags
        probabilities = F.softmax(logits, dim=-1)
        
        # Calculer l'entropie sur TOUTE la distribution
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=-1)
        
        # Entropie maximale théorique (distribution uniforme sur tous les tags)
        num_tags = logits.shape[-1]
        max_entropy = torch.log(torch.tensor(num_tags, dtype=torch.float))
        
        # Convertir en score de confiance (1 - entropie normalisée)
        confidence_scores = 1.0 - (entropy / max_entropy)
        
        return confidence_scores

    def _predict_sentence(self, tokens, return_confidence=False):
        """Prédit les POS tags pour une liste de tokens"""
        inputs = self.tokenizer(
            tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)
            
            if return_confidence:
                confidence_scores = self._compute_confidence_scores(logits)
        
        word_ids = inputs.word_ids(batch_index=0)
        
        predicted_tags = []
        predicted_confidences = [] if return_confidence else None
        
        current_word_id = -1
        
        for i, word_id in enumerate(word_ids):
            if word_id is None or word_id == current_word_id:
                continue
            current_word_id = word_id
            predicted_tag_id = predictions[0][i].item()
            predicted_tag = self.model.config.id2label[predicted_tag_id]
            predicted_tags.append(predicted_tag)
            
            if return_confidence:
                confidence = confidence_scores[0][i].item()
                predicted_confidences.append(confidence)
        
        if return_confidence:
            return predicted_tags, predicted_confidences
        return predicted_tags

    def _predict_batch_sentences(self, batch_tokens, return_confidence=False):
        """Prédit les POS tags pour un batch de phrases"""
        inputs = self.tokenizer(
            batch_tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)
            
            if return_confidence:
                confidence_scores = self._compute_confidence_scores(logits)
        
        batch_predicted_tags = []
        batch_predicted_confidences = [] if return_confidence else None
        
        for batch_idx in range(len(batch_tokens)):
            word_ids = inputs.word_ids(batch_index=batch_idx)
            predicted_tags = []
            predicted_confidences = [] if return_confidence else None
            current_word_id = -1
            
            for i, word_id in enumerate(word_ids):
                if word_id is None or word_id == current_word_id:
                    continue
                current_word_id = word_id
                predicted_tag_id = predictions[batch_idx][i].item()
                predicted_tag = self.model.config.id2label[predicted_tag_id]
                predicted_tags.append(predicted_tag)
                
                if return_confidence:
                    confidence = confidence_scores[batch_idx][i].item()
                    predicted_confidences.append(confidence)
            
            batch_predicted_tags.append(predicted_tags)
            if return_confidence:
                batch_predicted_confidences.append(predicted_confidences)
        
        if return_confidence:
            return batch_predicted_tags, batch_predicted_confidences
        return batch_predicted_tags

    # def _update_sentence_with_predictions(self, sentence, predicted_tags, predicted_confidences=None):
    #     """Met à jour une phrase CoNLL-U avec les prédictions et scores de confiance"""
    #     for i, (token, predicted_tag) in enumerate(zip(sentence, predicted_tags)):
    #         token['upos'] = predicted_tag
            
    #         # Ajouter le score de confiance si fourni
    #         if predicted_confidences is not None:
    #             confidence = predicted_confidences[i]
    #             print(token['misc'])
    #             if token['misc'] is None:
    #                 token['misc'] = f'Confidence={confidence:.4f}'
    #             else:
    #                 token['misc'] += f'|Confidence={confidence:.4f}'
        
    #     return sentence
    
    def _update_sentence_with_predictions(self, sentence, predicted_tags, predicted_confidences=None):
        """Met à jour une phrase CoNLL-U avec les prédictions et scores de confiance"""
        for i, (token, predicted_tag) in enumerate(zip(sentence, predicted_tags)):
            token['upos'] = predicted_tag
            
            # Ajouter le score de confiance si fourni
            if predicted_confidences is not None:
                confidence = predicted_confidences[i]
                
                # Initialiser misc comme dictionnaire si None
                if token['misc'] is None:
                    token['misc'] = {}
                
                # Ajouter ou mettre à jour le score de confiance
                token['misc']['Confidence'] = f'{confidence:.4f}'
        
        return sentence

    def tag_conllu_file(self, input_conllu_path, output_conllu_path, inference_mode="sentence", 
                       batch_size=8, window_size=5, stride=2, window_tokens=30, stride_tokens=10,
                       with_confidence=False):
        """
        Tague un fichier CoNLL-U complet en utilisant le modèle entraîné
        
        Args:
            with_confidence: Si True, calcule et inclut les scores de confiance
        """
        # Nettoyage GPU
        torch.cuda.empty_cache()
        gc.collect()

        self.logger.info(f"Chargement du fichier {input_conllu_path}...")
        with open(input_conllu_path, 'r', encoding='utf-8') as f:
            data = f.read()
        
        # Parser le CoNLL-U
        sentences = list(conllu.parse(data))
        self.logger.info(f"Nombre de phrases à traiter: {len(sentences)}")
        self.logger.info(f"Mode d'inférence: {inference_mode}")
        self.logger.info(f"Avec scores de confiance: {with_confidence}")
        
        if inference_mode == "sentence":
            tagged_sentences = self._tag_sentences_one_by_one(sentences, batch_size, with_confidence)
        elif inference_mode == "sentences_window":
            tagged_sentences = self._tag_with_sentences_window(sentences, window_size, stride, batch_size, with_confidence)
        elif inference_mode == "token_window":
            tagged_sentences = self._tag_with_token_windows(sentences, window_tokens, stride_tokens, batch_size, with_confidence)
        else:
            raise ValueError(f"Mode d'inférence non reconnu: {inference_mode}")
        
        # Écrire le fichier de sortie
        self.logger.info(f"Écriture du fichier taggé: {output_conllu_path}")
        with open(output_conllu_path, 'w', encoding='utf-8') as f:
            for sentence in tagged_sentences:
                f.write(sentence.serialize())
        
        self.logger.info("Tagging terminé!")

    def _tag_sentences_one_by_one(self, sentences, batch_size=8, with_confidence=False):
        """Tagging phrase par phrase avec traitement par batch"""
        tagged_sentences = []
        
        for i in range(0, len(sentences), batch_size):
            batch_sentences = sentences[i:i + batch_size]
            
            # Prédire tout le batch
            batch_tokens = []
            for sentence in batch_sentences:
                tokens = [token['form'] for token in sentence]
                batch_tokens.append(tokens)
            
            if with_confidence:
                batch_predicted_tags, batch_predicted_confidences = self._predict_batch_sentences(batch_tokens, return_confidence=True)
            else:
                batch_predicted_tags = self._predict_batch_sentences(batch_tokens, return_confidence=False)
            
            # Mettre à jour chaque phrase avec ses prédictions
            for j, (sentence, predicted_tags) in enumerate(zip(batch_sentences, batch_predicted_tags)):
                if with_confidence:
                    predicted_confidences = batch_predicted_confidences[j]
                    tagged_sentence = self._update_sentence_with_predictions(sentence, predicted_tags, predicted_confidences)
                else:
                    tagged_sentence = self._update_sentence_with_predictions(sentence, predicted_tags)
                tagged_sentences.append(tagged_sentence)
        
        return tagged_sentences

    def _tag_with_sentences_window(self, sentences, window_size=5, stride=2, batch_size=8, with_confidence=False):
        """Tagging avec fenêtre de phrases"""
        # Préparer toutes les fenêtres
        all_windows = []
        window_to_sentence_map = []
        
        for i in range(0, len(sentences), stride):
            window_end = min(i + window_size, len(sentences))
            window_sentences = sentences[i:window_end]
            
            if len(window_sentences) < window_size and i > 0:
                window_sentences = sentences[-window_size:]
            
            all_windows.append(window_sentences)
            window_to_sentence_map.append((i, window_end))
        
        # Traiter les fenêtres par batch
        tagged_sentences = [None] * len(sentences)  # Initialiser avec None
        
        for i in range(0, len(all_windows), batch_size):
            batch_windows = all_windows[i:i + batch_size]
            
            batch_tokens = []
            window_info = []  # Stocker les infos pour chaque fenêtre
            
            for window_sentences in batch_windows:
                # Concaténer les tokens de la fenêtre
                all_tokens = []
                sentence_boundaries = []
                
                for sent in window_sentences:
                    start_idx = len(all_tokens)
                    tokens = [token['form'] for token in sent]
                    all_tokens.extend(tokens)
                    end_idx = len(all_tokens)
                    sentence_boundaries.append((start_idx, end_idx))
                    
                    if sent != window_sentences[-1]:
                        all_tokens.append(self.tokenizer.sep_token)
                
                batch_tokens.append(all_tokens)
                window_info.append(sentence_boundaries)
            
            # Prédire le batch de fenêtres
            if with_confidence:
                batch_predicted_tags, batch_predicted_confidences = self._predict_batch_sentences(batch_tokens, return_confidence=True)
            else:
                batch_predicted_tags = self._predict_batch_sentences(batch_tokens, return_confidence=False)
            
            # Traiter les résultats
            for window_idx, (predicted_tags, sentence_boundaries) in enumerate(zip(batch_predicted_tags, window_info)):
                global_window_idx = i + window_idx
                if global_window_idx >= len(window_to_sentence_map):
                    continue
                    
                start_sentence_idx, end_sentence_idx = window_to_sentence_map[global_window_idx]
                
                # Séparer les prédictions par phrase
                for j, (start, end) in enumerate(sentence_boundaries):
                    sentence_global_idx = start_sentence_idx + j
                    if sentence_global_idx < len(sentences):
                        sentence_tags = predicted_tags[start:end]
                        
                        if with_confidence:
                            sentence_confidences = batch_predicted_confidences[window_idx][start:end]
                            tagged_sentence = self._update_sentence_with_predictions(
                                sentences[sentence_global_idx], sentence_tags, sentence_confidences
                            )
                        else:
                            tagged_sentence = self._update_sentence_with_predictions(
                                sentences[sentence_global_idx], sentence_tags
                            )
                        tagged_sentences[sentence_global_idx] = tagged_sentence
        
        # Vérifier que toutes les phrases ont été traitées
        for i, tagged_sentence in enumerate(tagged_sentences):
            if tagged_sentence is None:
                self.logger.warning(f"Phrase {i} non traitée, utilisation du mode phrase par phrase")
                tokens = [token['form'] for token in sentences[i]]
                if with_confidence:
                    predicted_tags, predicted_confidences = self._predict_sentence(tokens, return_confidence=True)
                    tagged_sentences[i] = self._update_sentence_with_predictions(sentences[i], predicted_tags, predicted_confidences)
                else:
                    predicted_tags = self._predict_sentence(tokens, return_confidence=False)
                    tagged_sentences[i] = self._update_sentence_with_predictions(sentences[i], predicted_tags)
        
        return tagged_sentences

    def _tag_with_token_windows(self, sentences, window_tokens=30, stride_tokens=10, batch_size=8, with_confidence=False):
        """Tagging avec fenêtre de tokens"""
        # Concaténer tous les tokens
        all_tokens = []
        sentence_boundaries = []
        
        for sentence in sentences:
            start_idx = len(all_tokens)
            tokens = [token['form'] for token in sentence]
            all_tokens.extend(tokens)
            end_idx = len(all_tokens)
            sentence_boundaries.append((start_idx, end_idx))
        
        self.logger.info(f"Total tokens: {len(all_tokens)}")
        
        # Créer des fenêtres de tokens
        windows = []
        window_boundaries = []
        
        for i in range(0, len(all_tokens) - window_tokens + 1, stride_tokens):
            window = all_tokens[i:i + window_tokens]
            windows.append(window)
            window_boundaries.append((i, i + window_tokens))
        
        self.logger.info(f"Nombre de fenêtres créées: {len(windows)}")
        
        # Prédire sur chaque fenêtre par batch
        all_predictions = [{} for _ in range(len(all_tokens))]
        all_confidences = [{} for _ in range(len(all_tokens))] if with_confidence else None
        
        for i in range(0, len(windows), batch_size):
            batch_windows = windows[i:i + batch_size]
            batch_boundaries = window_boundaries[i:i + batch_size]
            
            # Prédire le batch
            if with_confidence:
                batch_predicted_tags, batch_predicted_confidences = self._predict_batch_sentences(batch_windows, return_confidence=True)
            else:
                batch_predicted_tags = self._predict_batch_sentences(batch_windows, return_confidence=False)
            
            # Stocker les prédictions pour chaque token
            for window_idx, (predicted_tags, (start, end)) in enumerate(zip(batch_predicted_tags, batch_boundaries)):
                for j, tag in enumerate(predicted_tags):
                    token_idx = start + j
                    if token_idx < len(all_tokens):
                        if tag not in all_predictions[token_idx]:
                            all_predictions[token_idx][tag] = 0
                            if with_confidence:
                                all_confidences[token_idx][tag] = 0.0
                        all_predictions[token_idx][tag] += 1
                        
                        if with_confidence:
                            confidence = batch_predicted_confidences[window_idx][j]
                            all_confidences[token_idx][tag] += confidence
        
        # Choisir la prédiction la plus fréquente pour chaque token
        final_predictions = []
        final_confidences = [] if with_confidence else None
        
        for token_idx in range(len(all_tokens)):
            if all_predictions[token_idx]:
                best_tag = max(all_predictions[token_idx].items(), key=lambda x: x[1])[0]
                final_predictions.append(best_tag)
                
                if with_confidence:
                    # Confiance moyenne pour le tag choisi
                    avg_confidence = all_confidences[token_idx][best_tag] / all_predictions[token_idx][best_tag]
                    final_confidences.append(avg_confidence)
            else:
                final_predictions.append("X")
                if with_confidence:
                    final_confidences.append(0.0)
        
        # Reconstruire les phrases
        tagged_sentences = []
        for start, end in sentence_boundaries:
            sentence_tokens = sentences[len(tagged_sentences)]
            sentence_predictions = final_predictions[start:end]
            
            if with_confidence:
                sentence_confidences = final_confidences[start:end]
                tagged_sentence = self._update_sentence_with_predictions(sentence_tokens, sentence_predictions, sentence_confidences)
            else:
                tagged_sentence = self._update_sentence_with_predictions(sentence_tokens, sentence_predictions)
            tagged_sentences.append(tagged_sentence)
        
        return tagged_sentences

    def analyze_confidence_distribution(self, input_conllu_path, output_stats_path=None):
        """
        Analyse la distribution des scores de confiance par tag POS
        """
        self.logger.info("Analyse de la distribution des scores de confiance...")
        
        with open(input_conllu_path, 'r', encoding='utf-8') as f:
            data = f.read()
        
        sentences = list(conllu.parse(data))
        
        confidence_by_tag = {}
        
        for sentence in sentences:
            for token in sentence:
                # Extraire le score de confiance depuis le dictionnaire misc
                misc_dict = token.get('misc', {})
                
                if misc_dict and 'Confidence' in misc_dict:
                    try:
                        confidence = float(misc_dict['Confidence'])
                        tag = token['upos']
                        
                        if tag not in confidence_by_tag:
                            confidence_by_tag[tag] = []
                        confidence_by_tag[tag].append(confidence)
                    except (ValueError, TypeError) as e:
                        # Gérer les erreurs de conversion
                        self.logger.warning(f"Erreur de conversion pour le token {token.get('form', 'unknown')}: {e}")
                
        # Calculer les statistiques
        stats = {}
        for tag, confidences in confidence_by_tag.items():
            if confidences:  # Éviter les listes vides
                stats[tag] = {
                    'count': len(confidences),
                    'mean': np.mean(confidences),
                    'std': np.std(confidences),
                    'min': np.min(confidences),
                    'max': np.max(confidences),
                    'median': np.median(confidences)
                }
        
        if output_stats_path:
            with open(output_stats_path, 'w', encoding='utf-8') as f:
                f.write("Statistiques de confiance par tag POS\n")
                f.write("=" * 50 + "\n")
                for tag, tag_stats in stats.items():
                    f.write(f"\nTag: {tag}\n")
                    f.write(f"  Nombre d'occurrences: {tag_stats['count']}\n")
                    f.write(f"  Confiance moyenne: {tag_stats['mean']:.4f}\n")
                    f.write(f"  Écart-type: {tag_stats['std']:.4f}\n")
                    f.write(f"  Minimum: {tag_stats['min']:.4f}\n")
                    f.write(f"  Maximum: {tag_stats['max']:.4f}\n")
                    f.write(f"  Médiane: {tag_stats['median']:.4f}\n")
        
        return stats

class POSTaggerTrainer(POSTagger):
    def __init__(self, model_name):
        super().__init__(model_name)
        self.model_name = model_name

    def parse_conllu_basic(self, file_path):
        """Mode 1: Phrases intactes"""
        sentences_tokens = []
        sentences_tags = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = f.read()
        
        for token_list in conllu.parse(data):
            sentence_tokens = []
            sentence_tags = []
            for token in token_list:
                sentence_tokens.append(token['form'])
                sentence_tags.append(token['upos'])
            sentences_tokens.append(sentence_tokens)
            sentences_tags.append(sentence_tags)
        
        self.logger.info(f"Nombre de phrases dans {file_path}: {len(sentences_tokens)}")
        return sentences_tokens, sentences_tags

    def parse_conllu_sentences_window(self, file_path, window_size=5, stride=2):
        """Mode 2: Fenêtres de phrases"""
        sentences = []
        pos_tags = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = f.read()
        
        for token_list in conllu.parse(data):
            sentence = []
            tags = []
            for token in token_list:
                sentence.append(token['form'])
                tags.append(token['upos'])
            sentences.append(sentence)
            pos_tags.append(tags)
        
        windowed_sentences = []
        windowed_tags = []
        sep_token = self.tokenizer.sep_token
        
        for i in range(0, len(sentences) - window_size + 1, stride):
            window_tokens = []
            window_labels = []
            
            for j in range(window_size):
                window_tokens.extend(sentences[i + j])
                window_labels.extend(pos_tags[i + j])
                
                if j < window_size - 1:
                    window_tokens.append(sep_token)
                    window_labels.append("SEP")
            
            windowed_sentences.append(window_tokens)
            windowed_tags.append(window_labels)
        
        return windowed_sentences, windowed_tags

    def parse_conllu_token_windows(self, file_path, window_tokens=30, stride_tokens=10):
        """Mode 3: Fenêtres de tokens"""
        all_tokens = []
        all_tags = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = f.read()
        
        for token_list in conllu.parse(data):
            for token in token_list:
                all_tokens.append(token['form'])
                all_tags.append(token['upos'])
        
        self.logger.info(f"Total tokens dans {file_path}: {len(all_tokens)}")
        
        windowed_sentences = []
        windowed_tags = []
        
        for i in range(0, len(all_tokens) - window_tokens + 1, stride_tokens):
            window_tokens_slice = all_tokens[i:i + window_tokens]
            window_tags_slice = all_tags[i:i + window_tokens]
            
            windowed_sentences.append(window_tokens_slice)
            windowed_tags.append(window_tags_slice)
        
        self.logger.info(f"Nombre de fenêtres créées: {len(windowed_sentences)}")
        return windowed_sentences, windowed_tags

    def tokenize_and_align_labels(self, sentences, tags, tag2id):
        tokenized_inputs = self.tokenizer(
            sentences,
            truncation=True,
            padding=False,
            is_split_into_words=True,
            max_length=512,
            return_offsets_mapping=True
        )
        
        labels = []
        for i, label in enumerate(tags):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    if word_idx < len(label):
                        label_ids.append(tag2id[label[word_idx]])
                    else:
                        label_ids.append(tag2id.get("SEP", -100))
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            
            labels.append(label_ids)
        
        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    def compute_metrics(self, eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)
        
        true_predictions = [
            self.model.config.id2label[p] for (p, l) in zip(predictions.flatten(), labels.flatten()) 
            if l != -100
        ]
        true_labels = [
            self.model.config.id2label[l] for (p, l) in zip(predictions.flatten(), labels.flatten()) 
            if l != -100
        ]
        
        accuracy = accuracy_score(true_labels, true_predictions)
        
        tag_accuracies = {}
        for tag in set(true_labels):
            if tag == "SEP":
                continue
            indices = [i for i, lbl in enumerate(true_labels) if lbl == tag]
            if len(indices) > 0:
                tag_correct = sum(1 for i in indices if true_predictions[i] == tag)
                tag_accuracies[tag] = tag_correct / len(indices)
        
        return {
            "accuracy": accuracy,
            **{f"accuracy_{tag}": acc for tag, acc in tag_accuracies.items() if acc > 0}
        }

    def create_model_card(self, args, best_metrics, training_duration):
        """Crée un fichier README.md pour le modèle Hugging Face"""
        model_card = f"""---
        language: {args.language if hasattr(args, 'language') else 'multilingual'}
        license: {args.license if hasattr(args, 'license') else 'apache-2.0'}
        tags:
        - token-classification
        - pos-tagging
        - named-entity-recognition
        datasets:
        - custom-conllu
        ---

        # {os.path.basename(args.hf_repo) if hasattr(args, 'hf_repo') else 'POS-Tagger'}

        Modèle de classification de tokens ({args.mode}) fine-tuné pour le tagging POS.

        ## Détails du modèle

        - **Modèle de base:** {args.model_name}
        - **Type de tâche:** Token Classification
        - **Language:** {args.language if hasattr(args, 'language') else 'Non spécifié'}

        ## Métriques d'entraînement

        | Métrique | Valeur |
        |----------|--------|
        | Accuracy | {best_metrics.get('eval_accuracy', 'N/A'):.4f} |
        | Durée d'entraînement | {training_duration} |

        ## Métriques détaillées par tag

        """
        # Ajouter les métriques par tag
        for key, value in best_metrics.items():
            if key.startswith('eval_accuracy_') and key != 'eval_accuracy':
                tag_name = key.replace('eval_accuracy_', '')
                model_card += f"| {tag_name} | {value:.4f} |\n"

        model_card += f"""
        ## Paramètres d'entraînement

        - **Mode:** {args.mode}
        - **Learning rate:** {args.learning_rate}
        - **Batch size:** {args.batch_size}
        - **Epochs:** {args.epochs}
        - **Weight decay:** {args.weight_decay}

        ## Utilisation

        ```python
        from transformers import AutoTokenizer, AutoModelForTokenClassification

        tokenizer = AutoTokenizer.from_pretrained("{args.hf_repo if hasattr(args, 'hf_repo') else 'your-username/your-model-name'}")
        model = AutoModelForTokenClassification.from_pretrained("{args.hf_repo if hasattr(args, 'hf_repo') else 'your-username/your-model-name'}")
        ```

        ## Données d'entraînement

        - **Fichier d'entraînement:** {os.path.basename(args.train_file)}
        - **Fichier de validation:** {os.path.basename(args.dev_file)}
        """

        return model_card

    def push_to_hub(self, args, best_metrics, training_duration):
        """Pousse le modèle sur Hugging Face Hub"""
        try:
            from huggingface_hub import HfApi, ModelCard
            import huggingface_hub
            
            if not hasattr(args, 'hf_token') or not args.hf_token:
                self.logger.warning("Token Hugging Face non fourni, impossible de pousser le modèle")
                return
            
            huggingface_hub.login(token=args.hf_token)
            
            model_card_content = self.create_model_card(args, best_metrics, training_duration)
            
            api = HfApi()
            api.create_repo(
                repo_id=args.hf_repo,
                token=args.hf_token,
                exist_ok=True,
                private=getattr(args, 'private', False)
            )
            
            self.model.push_to_hub(
                args.hf_repo,
                use_auth_token=args.hf_token,
                commit_message=f"Training completed - Accuracy: {best_metrics.get('eval_accuracy', 0):.4f}"
            )
            self.tokenizer.push_to_hub(
                args.hf_repo,
                use_auth_token=args.hf_token,
                commit_message="Add tokenizer"
            )
            
            card = ModelCard(model_card_content)
            card.push_to_hub(
                args.hf_repo,
                token=args.hf_token
            )
            
            self.logger.info(f"Modèle poussé avec succès sur Hugging Face Hub: {args.hf_repo}")
            
        except ImportError:
            self.logger.error("huggingface_hub non installé. Installez-le avec: pip install huggingface_hub")
        except Exception as e:
            self.logger.error(f"Erreur lors du push sur Hugging Face Hub: {e}")

    def train(self, args):
        # Nettoyage GPU
        torch.cuda.empty_cache()
        gc.collect()

        # Création du répertoire de sortie
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Configuration des logs
        self.setup_logging()
        
        self.logger.info("=== DÉBUT DE L'ENTRAÎNEMENT ===")
        self.logger.info(f"Modèle: {args.model_name}")
        self.logger.info(f"Mode: {args.mode}")
        self.logger.info(f"Répertoire de sortie: {args.output_dir}")

        # Chargement des données selon le mode
        self.logger.info(f"Chargement des données en mode: {args.mode}")
        
        if args.mode == "basic":
            train_sentences, train_tags = self.parse_conllu_basic(args.train_file)
            val_sentences, val_tags = self.parse_conllu_basic(args.dev_file)
        elif args.mode == "sentences_window":
            train_sentences, train_tags = self.parse_conllu_sentences_window(
                args.train_file, args.window_size, args.stride
            )
            val_sentences, val_tags = self.parse_conllu_sentences_window(
                args.dev_file, args.window_size, args.stride
            )
        elif args.mode == "token_window":
            train_sentences, train_tags = self.parse_conllu_token_windows(
                args.train_file, args.window_tokens, args.stride_tokens
            )
            val_sentences, val_tags = self.parse_conllu_token_windows(
                args.dev_file, args.window_tokens, args.stride_tokens
            )
        else:
            raise ValueError(f"Mode non reconnu: {args.mode}")

        # Statistiques
        self.logger.info("=== STATISTIQUES ===")
        self.logger.info(f"Train: {len(train_sentences)} séquences")
        self.logger.info(f"Validation: {len(val_sentences)} séquences")

        # Création du mapping des tags
        all_tags = [tag for sublist in train_tags for tag in sublist]
        if args.mode in ["sentences_window", "token_window"]:
            all_tags.append("SEP")
        
        tag_counts = Counter(all_tags)
        unique_tags = sorted(tag_counts.keys())
        tag2id = {tag: id for id, tag in enumerate(unique_tags)}
        id2tag = {id: tag for tag, id in tag2id.items()}

        self.logger.info(f"Tags uniques ({len(unique_tags)}): {unique_tags}")

        # Tokenization
        self.logger.info("Tokenization des données...")
        train_encodings = self.tokenize_and_align_labels(train_sentences, train_tags, tag2id)
        val_encodings = self.tokenize_and_align_labels(val_sentences, val_tags, tag2id)

        train_dataset = Dataset.from_dict({
            'input_ids': train_encodings['input_ids'],
            'attention_mask': train_encodings['attention_mask'],
            'labels': train_encodings['labels']
        })

        val_dataset = Dataset.from_dict({
            'input_ids': val_encodings['input_ids'],
            'attention_mask': val_encodings['attention_mask'],
            'labels': val_encodings['labels']
        })

        # Chargement du modèle
        self.logger.info("Chargement du modèle...")
        self.model = AutoModelForTokenClassification.from_pretrained(
            args.model_name,
            num_labels=len(unique_tags),
            id2label=id2tag,
            label2id=tag2id,
            ignore_mismatched_sizes=True
        )

        # Configuration d'entraînement
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            weight_decay=args.weight_decay,
            seed=args.seed,
            logging_dir=os.path.join(args.output_dir, 'logs'),
            logging_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            save_total_limit=1,
            report_to=None,
            warmup_steps=args.warmup_steps,
            disable_tqdm=True,
            logging_strategy="steps",
            log_level="warning",
        )

        data_collator = DataCollatorForTokenClassification(self.tokenizer, padding=True)

        # Création du Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
            compute_metrics=self.compute_metrics,
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=args.patience,
                    early_stopping_threshold=0.001
                )
            ]
        )

        # Entraînement
        self.logger.info(f"Début de l'entraînement ({args.mode})")
        start_time = datetime.now()
        
        train_result = trainer.train()
        end_time = datetime.now()
        
        training_duration = end_time - start_time
        self.logger.info(f"Entraînement terminé en {training_duration}")

        # Sauvegarde du modèle
        self.logger.info("Sauvegarde du modèle...")
        trainer.save_model(args.output_dir)
        self.tokenizer.save_pretrained(args.output_dir)

        # Évaluation finale
        self.logger.info("=== ÉVALUATION FINALE ===")
        best_metrics = trainer.evaluate()
        self.logger.info(f"Accuracy finale: {best_metrics['eval_accuracy']:.4f}")
        
        for key, value in best_metrics.items():
            if "accuracy" in key and key != "eval_accuracy":
                self.logger.info(f"{key}: {value:.4f}")

        self.logger.info(f"Modèle sauvegardé dans: {args.output_dir}")
        
        # Sauvegarde des paramètres d'entraînement
        training_config = {
            "model_name": args.model_name,
            "mode": args.mode,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "patience": args.patience,
            "training_duration_seconds": training_duration.total_seconds(),
            "training_start": start_time.isoformat(),
            "training_end": end_time.isoformat(),
        }
        
        if args.mode == "sentences_window":
            training_config.update({
                "window_size": args.window_size,
                "stride": args.stride
            })
        elif args.mode == "token_window":
            training_config.update({
                "window_tokens": args.window_tokens,
                "stride_tokens": args.stride_tokens
            })
        
        config_file = os.path.join(args.output_dir, 'training_config.json')
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(training_config, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Configuration d'entraînement sauvegardée dans: {config_file}")
        
        # Push vers Hugging Face Hub si demandé
        if hasattr(args, 'hf_token') and args.hf_token and hasattr(args, 'hf_repo') and args.hf_repo:
            self.logger.info("Pushing model to Hugging Face Hub...")
            self.push_to_hub(args, best_metrics, training_duration)

def main():
    parser = argparse.ArgumentParser(description="Entraînement et inférence de tagger POS avec Hugging Face")
    
    subparsers = parser.add_subparsers(dest='command', help='Commande à exécuter')
    
    # Parser pour l'entraînement
    train_parser = subparsers.add_parser('train', help='Entraîner un modèle')
    
    # Arguments obligatoires pour l'entraînement
    train_parser.add_argument("--train_file", type=str, required=True, help="Fichier CoNLL-U d'entraînement")
    train_parser.add_argument("--dev_file", type=str, required=True, help="Fichier CoNLL-U de validation")
    train_parser.add_argument("--output_dir", type=str, required=True, help="Répertoire de sortie du modèle")
    
    # Mode d'entraînement
    train_parser.add_argument("--mode", type=str, required=True, 
                       choices=["basic", "sentences_window", "token_window"],
                       help="Mode d'entraînement: basic, sentences_window, token_window")
    
    # Paramètres du modèle
    train_parser.add_argument("--model_name", type=str, default="FacebookAI/xlm-roberta-large",
                       help="Nom du modèle Hugging Face (défaut: FacebookAI/xlm-roberta-large)")
    
    # Paramètres d'entraînement
    train_parser.add_argument("--learning_rate", type=float, default=2e-5, help="Taux d'apprentissage")
    train_parser.add_argument("--batch_size", type=int, default=16, help="Taille de batch par device")
    train_parser.add_argument("--epochs", type=int, default=20, help="Nombre d'époques")
    train_parser.add_argument("--weight_decay", type=float, default=0.01, help="Pénalité de poids")
    train_parser.add_argument("--warmup_steps", type=int, default=500, help="Steps de warmup")
    train_parser.add_argument("--patience", type=int, default=3, help="Patience pour early stopping")
    train_parser.add_argument("--seed", type=int, default=42, help="Seed d'initialisation aléatoire; defaut=42")
    
    # Paramètres spécifiques aux modes
    train_parser.add_argument("--window_size", type=int, default=5, 
                       help="Taille de fenêtre pour sentences_window mode")
    train_parser.add_argument("--stride", type=int, default=2, 
                       help="Stride pour sentences_window mode")
    train_parser.add_argument("--window_tokens", type=int, default=30, 
                       help="Nombre de tokens par fenêtre pour token_window mode")
    train_parser.add_argument("--stride_tokens", type=int, default=10, 
                       help="Stride en tokens pour token_window mode")
    
    # Arguments pour Hugging Face Hub
    train_parser.add_argument("--hf_token", type=str, help="Token Hugging Face pour pousser le modèle")
    train_parser.add_argument("--hf_repo", type=str, help="Nom du repository Hugging Face (ex: 'username/model-name')")
    train_parser.add_argument("--private", action="store_true", help="Créer un repository privé")
    train_parser.add_argument("--language", type=str, default="multilingual", help="Langue du modèle")
    train_parser.add_argument("--license", type=str, default="apache-2.0", help="License du modèle")
    
    # Parser pour l'inférence
    infer_parser = subparsers.add_parser('infer', help='Tagger un fichier avec un modèle entraîné')
    
    # Arguments pour l'inférence
    infer_parser.add_argument("--model_path", type=str, required=True, help="Chemin vers le modèle entraîné")
    infer_parser.add_argument("--input_file", type=str, required=True, help="Fichier CoNLL-U à tagger")
    infer_parser.add_argument("--output_file", type=str, required=True, help="Fichier de sortie taggé")
    infer_parser.add_argument("--inference_mode", type=str, default="sentence",
                       choices=["sentence", "sentences_window", "token_window"],
                       help="Mode d'inférence: sentence, sentences_window, token_window")
    infer_parser.add_argument("--with_confidence", action="store_true", 
                       help="Calculer et inclure les scores de confiance")
    infer_parser.add_argument("--stats_file", type=str, 
                       help="Fichier de sortie pour les statistiques de confiance")
    infer_parser.add_argument("--batch_size", type=int, default=8, help="Taille de batch pour l'inférence")
    infer_parser.add_argument("--window_size", type=int, default=5, help="Taille de fenêtre pour sentences_window")
    infer_parser.add_argument("--stride", type=int, default=2, help="Stride pour sentences_window")
    infer_parser.add_argument("--window_tokens", type=int, default=30, help="Taille de fenêtre pour token_window")
    infer_parser.add_argument("--stride_tokens", type=int, default=10, help="Stride pour token_window")
    
    args = parser.parse_args()
    
    if args.command == 'train':
        trainer = POSTaggerTrainer(args.model_name)
        trainer.train(args)
    elif args.command == 'infer':
        tagger = POSTagger(args.model_path)
        tagger.setup_logging()
        tagger.tag_conllu_file(
            input_conllu_path=args.input_file,
            output_conllu_path=args.output_file,
            inference_mode=args.inference_mode,
            batch_size=args.batch_size,
            window_size=args.window_size,
            stride=args.stride,
            window_tokens=args.window_tokens,
            stride_tokens=args.stride_tokens,
            with_confidence=args.with_confidence
        )
        
        # Analyser les statistiques de confiance si demandé
        if args.with_confidence and args.stats_file:
            stats = tagger.analyze_confidence_distribution(args.output_file, args.stats_file)
            tagger.logger.info(f"Statistiques de confiance sauvegardées dans: {args.stats_file}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()