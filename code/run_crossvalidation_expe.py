import os
import sys
import json
import subprocess
from datetime import datetime
import pandas as pd
import conllu
from transformers_tagger import POSTagger
import torch
import gc
import numpy as np
from collections import defaultdict

class POSExperimentWithCrossValidation:
    def __init__(self, base_output_dir="experiments", n_seeds=5):
        self.base_output_dir = base_output_dir
        self.n_seeds = n_seeds
        self.seeds = [42, 123, 456, 789, 444][:n_seeds]  # 5 seeds différentes
        self.experiment_name = f"exp_cv_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_dir = os.path.join(base_output_dir, self.experiment_name)
        
        # Créer la structure de dossiers
        self._create_directory_structure()
        
    def _create_directory_structure(self):
        """Crée la structure de dossiers pour l'expérience avec validation croisée"""
        directories = {
            'models': ['basic', 'sentences_window', 'token_window'],
            'tagged': ['basic', 'sentences_window', 'token_window'],
            'results': [],
            'logs': [],
            'cv_results': []
        }
        
        for main_dir, sub_dirs in directories.items():
            main_path = os.path.join(self.experiment_dir, main_dir)
            os.makedirs(main_path, exist_ok=True)
            
            for sub_dir in sub_dirs:
                sub_path = os.path.join(main_path, sub_dir)
                os.makedirs(sub_path, exist_ok=True)
                
                # Créer des sous-dossiers pour chaque seed
                for seed in self.seeds:
                    seed_path = os.path.join(sub_path, f"seed_{seed}")
                    os.makedirs(seed_path, exist_ok=True)
    
    def train_models_with_cv(self, train_file, dev_file, model_name="FacebookAI/xlm-roberta-large", 
                            training_params=None):
        """
        Entraîne les 3 modèles avec 5 seeds différentes pour chaque type
        """
        torch.cuda.empty_cache()
        gc.collect()

        if training_params is None:
            training_params = {
                'learning_rate': 2e-5,
                'batch_size': 16,
                'epochs': 100,
                'weight_decay': 0.01,
                'warmup_steps': 500,
                'patience': 100
            }
        
        models_config = {
            'token_window': {
                'mode': 'token_window',
                'window_size': None,
                'stride': None,
                'window_tokens': 30,
                'stride_tokens': 10
            },
            'basic': {
                'mode': 'basic',
                'window_size': None,
                'stride': None,
                'window_tokens': None,
                'stride_tokens': None
            },
            'sentences_window': {
                'mode': 'sentences_window', 
                'window_size': 5,
                'stride': 2,
                'window_tokens': None,
                'stride_tokens': None
            },
        }
        
        trained_models = defaultdict(dict)
        
        for model_type, config in models_config.items():
            print(f"\n=== ENTRAÎNEMENT DU MODÈLE {model_type.upper()} AVEC {self.n_seeds} SEEDS ===")
            
            for seed in self.seeds:
                print(f"\n  Seed: {seed}")
                
                output_dir = os.path.join(
                    "/mnt/PROJET_CAENNAIS/expe_parsing/expe_transformers_tagger_crossval_RH", 
                    'models', model_type, f"seed_{seed}"
                )
                
                # Construire la commande d'entraînement avec seed
                cmd = [
                    'python', 'transformers_tagger.py', 'train',
                    '--train_file', train_file,
                    '--dev_file', dev_file,
                    '--output_dir', output_dir,
                    '--model_name', model_name,
                    '--mode', config['mode'],
                    '--learning_rate', str(training_params['learning_rate']),
                    '--batch_size', str(training_params['batch_size']),
                    '--epochs', str(training_params['epochs']),
                    '--weight_decay', str(training_params['weight_decay']),
                    '--warmup_steps', str(training_params['warmup_steps']),
                    '--patience', str(training_params['patience'])
                ]
                
                # Ajouter les paramètres spécifiques au mode
                if config['window_size']:
                    cmd.extend(['--window_size', str(config['window_size'])])
                if config['stride']:
                    cmd.extend(['--stride', str(config['stride'])])
                if config['window_tokens']:
                    cmd.extend(['--window_tokens', str(config['window_tokens'])])
                if config['stride_tokens']:
                    cmd.extend(['--stride_tokens', str(config['stride_tokens'])])
                
                # Ajouter la seed comme variable d'environnement
                env = os.environ.copy()
                env['PYTHONHASHSEED'] = str(seed)
                env['CUDA_LAUNCH_BLOCKING'] = '1'
                
                # Exécuter l'entraînement
                try:
                    result = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
                    print(f"    Entraînement {model_type} seed {seed} terminé avec succès")
                    trained_models[model_type][seed] = output_dir
                    
                    # Sauvegarder les logs
                    log_file = os.path.join(self.experiment_dir, 'logs', model_type, f"seed_{seed}", 'train.log')
                    os.makedirs(os.path.dirname(log_file), exist_ok=True)
                    with open(log_file, 'w', encoding='utf-8') as f:
                        f.write(result.stdout)
                        if result.stderr:
                            f.write("\n=== STDERR ===\n")
                            f.write(result.stderr)
                            
                except subprocess.CalledProcessError as e:
                    print(f"    Erreur lors de l'entraînement {model_type} seed {seed}: {e}")
                    print(f"    Stdout: {e.stdout}")
                    print(f"    Stderr: {e.stderr}")
        
        return trained_models
    
    def tag_files_with_all_combinations(self, models, files_to_tag, gold_files=None):
        """
        Tague les fichiers avec toutes les combinaisons modèle/seed/inférence
        """
        tagging_results = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        
        inference_modes = {
            'sentence': {'batch_size': 8},
            'sentences_window': {'batch_size': 8, 'window_size': 5, 'stride': 2},
            'token_window': {'batch_size': 8, 'window_tokens': 30, 'stride_tokens': 10}
        }
        
        for model_type, seeds_dict in models.items():
            print(f"\n=== TAGGING AVEC LE MODÈLE {model_type.upper()} ===")
            
            for seed, model_path in seeds_dict.items():
                print(f"\n  Seed: {seed}")
                
                for inference_mode, inference_params in inference_modes.items():
                    print(f"    Mode d'inférence: {inference_mode}")
                    
                    for file_id, input_file in files_to_tag.items():
                        print(f"      Taggage du fichier: {input_file}")
                        torch.cuda.empty_cache()
                        gc.collect()
                        
                        # Nom du fichier de sortie avec modèle/seed/mode d'inférence
                        input_basename = os.path.basename(input_file)
                        output_filename = f"{model_type}_seed{seed}_{inference_mode}_{input_basename}"
                        output_file = os.path.join(
                            self.experiment_dir, 'tagged', model_type, f"seed_{seed}", output_filename
                        )
                        
                        # Construire la commande d'inférence
                        cmd = [
                            'python', 'transformers_tagger.py', 'infer',
                            '--model_path', model_path,
                            '--input_file', input_file,
                            '--output_file', output_file,
                            '--inference_mode', inference_mode,
                            '--batch_size', str(inference_params['batch_size'])
                        ]
                        
                        # Ajouter les paramètres spécifiques au mode d'inférence
                        if inference_mode == 'sentences_window':
                            cmd.extend(['--window_size', str(inference_params['window_size'])])
                            cmd.extend(['--stride', str(inference_params['stride'])])
                        elif inference_mode == 'token_window':
                            cmd.extend(['--window_tokens', str(inference_params['window_tokens'])])
                            cmd.extend(['--stride_tokens', str(inference_params['stride_tokens'])])
                        
                        # Exécuter le tagging
                        try:
                            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                            print(f"      Tagging de {input_basename} terminé")
                            
                            tagging_results[model_type][seed][inference_mode][file_id] = {
                                'input_file': input_file,
                                'output_file': output_file,
                                'gold_file': gold_files.get(file_id) if gold_files else None
                            }
                            
                            # Sauvegarder les logs
                            log_file = os.path.join(
                                self.experiment_dir, 'logs', model_type, f"seed_{seed}", 
                                f"tag_{inference_mode}_{file_id}.log"
                            )
                            with open(log_file, 'w', encoding='utf-8') as f:
                                f.write(result.stdout)
                                if result.stderr:
                                    f.write("\n=== STDERR ===\n")
                                    f.write(result.stderr)
                                    
                        except subprocess.CalledProcessError as e:
                            print(f"      Erreur lors du tagging {file_id}: {e}")
                            print(f"      Stdout: {e.stdout}")
                            print(f"      Stderr: {e.stderr}")
        
        return tagging_results
    
    def evaluate_accuracy_with_cv(self, tagging_results):
        """
        Évalue l'accuracy de toutes les combinaisons et calcule les moyennes par modèle
        """
        detailed_results = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        summary_results = defaultdict(lambda: defaultdict(dict))
        
        for model_type, seeds_dict in tagging_results.items():
            print(f"\n=== ÉVALUATION DU MODÈLE {model_type.upper()} ===")
            
            # Stocker tous les résultats par seed pour calculer les moyennes
            accuracy_accumulator = defaultdict(lambda: defaultdict(list))
            
            for seed, inference_modes in seeds_dict.items():
                print(f"\n  Seed: {seed}")
                
                for inference_mode, files in inference_modes.items():
                    print(f"    Mode d'inférence: {inference_mode}")
                    
                    for file_id, file_info in files.items():
                        if file_info['gold_file']:
                            print(f"      Évaluation du fichier: {file_info['output_file']}")
                            
                            accuracy = self._compute_accuracy(file_info['output_file'], file_info['gold_file'])
                            
                            detailed_results[model_type][seed][inference_mode][file_id] = {
                                'tagged_file': file_info['output_file'],
                                'gold_file': file_info['gold_file'],
                                'accuracy': accuracy
                            }
                            
                            # Accumuler pour le calcul de moyenne
                            accuracy_accumulator[inference_mode][file_id].append(accuracy)
                            
                            print(f"      Accuracy: {accuracy:.4f}")
                        else:
                            print(f"      Pas de fichier gold pour {file_id}, évaluation ignorée")
                            detailed_results[model_type][seed][inference_mode][file_id] = {
                                'tagged_file': file_info['output_file'],
                                'gold_file': None,
                                'accuracy': None
                            }
            
            # Calculer les moyennes pour ce modèle
            print(f"\n  === MOYENNES POUR {model_type.upper()} ===")
            for inference_mode, files_acc in accuracy_accumulator.items():
                summary_results[model_type][inference_mode] = {}
                for file_id, accuracies in files_acc.items():
                    mean_accuracy = np.mean(accuracies)
                    std_accuracy = np.std(accuracies)
                    summary_results[model_type][inference_mode][file_id] = {
                        'mean_accuracy': mean_accuracy,
                        'std_accuracy': std_accuracy,
                        'n_seeds': len(accuracies),
                        'all_accuracies': accuracies
                    }
                    print(f"    {inference_mode} - {file_id}: {mean_accuracy:.4f} ± {std_accuracy:.4f}")
        
        return detailed_results, summary_results
    
    def _compute_accuracy(self, tagged_file, gold_file):
        """
        Calcule l'accuracy entre un fichier taggé et un fichier gold
        """
        try:
            # Lire les fichiers CoNLL-U
            with open(tagged_file, 'r', encoding='utf-8') as f:
                tagged_data = f.read()
            with open(gold_file, 'r', encoding='utf-8') as f:
                gold_data = f.read()
            
            # Parser les fichiers
            tagged_sentences = list(conllu.parse(tagged_data))
            gold_sentences = list(conllu.parse(gold_data))
            
            # Compter les correspondances
            total_tokens = 0
            correct_tokens = 0
            
            for tagged_sent, gold_sent in zip(tagged_sentences, gold_sentences):
                for tagged_token, gold_token in zip(tagged_sent, gold_sent):
                    total_tokens += 1
                    if tagged_token['upos'] == gold_token['upos']:
                        correct_tokens += 1
            
            accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0
            return accuracy
            
        except Exception as e:
            print(f"Erreur lors du calcul de l'accuracy: {e}")
            return 0
    
    def generate_cv_report(self, detailed_results, summary_results, trained_models, tagging_results):
        """
        Génère un rapport complet avec les résultats de validation croisée
        """
        report = {
            'experiment_name': self.experiment_name,
            'experiment_dir': self.experiment_dir,
            'timestamp': datetime.now().isoformat(),
            'n_seeds': self.n_seeds,
            'seeds_used': self.seeds,
            'models_trained': list(trained_models.keys()),
            'detailed_results': detailed_results,
            'summary_results': summary_results,
            'file_mappings': tagging_results
        }
        
        # Sauvegarder le rapport JSON détaillé
        report_file = os.path.join(self.experiment_dir, 'results', 'cv_experiment_report.json')
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # Générer un rapport CSV détaillé
        self._generate_detailed_csv_report(detailed_results, report_file.replace('.json', '_detailed.csv'))
        
        # Générer un rapport CSV des moyennes
        self._generate_summary_csv_report(summary_results, report_file.replace('.json', '_summary.csv'))
        
        # Générer un rapport texte lisible
        self._generate_cv_text_report(report, report_file.replace('.json', '.txt'))
        
        # Générer un tableau comparatif des moyennes
        self._generate_cv_comparison_table(summary_results, report_file.replace('.json', '_comparison.csv'))
        
        return report_file
    
    def _generate_detailed_csv_report(self, detailed_results, csv_file):
        """Génère un rapport CSV détaillé avec tous les seeds"""
        rows = []
        
        for model_type, seeds_dict in detailed_results.items():
            for seed, inference_modes in seeds_dict.items():
                for inference_mode, files in inference_modes.items():
                    for file_id, file_info in files.items():
                        rows.append({
                            'model_type': model_type,
                            'seed': seed,
                            'inference_mode': inference_mode,
                            'file_id': file_id,
                            'accuracy': file_info['accuracy'],
                            'tagged_file': file_info['tagged_file'],
                            'gold_file': file_info['gold_file']
                        })
        
        df = pd.DataFrame(rows)
        df.to_csv(csv_file, index=False, encoding='utf-8')
    
    def _generate_summary_csv_report(self, summary_results, csv_file):
        """Génère un rapport CSV avec les moyennes et écarts-types"""
        rows = []
        
        for model_type, inference_modes in summary_results.items():
            for inference_mode, files in inference_modes.items():
                for file_id, stats in files.items():
                    rows.append({
                        'model_type': model_type,
                        'inference_mode': inference_mode,
                        'file_id': file_id,
                        'mean_accuracy': stats['mean_accuracy'],
                        'std_accuracy': stats['std_accuracy'],
                        'n_seeds': stats['n_seeds'],
                        'min_accuracy': min(stats['all_accuracies']),
                        'max_accuracy': max(stats['all_accuracies'])
                    })
        
        df = pd.DataFrame(rows)
        df.to_csv(csv_file, index=False, encoding='utf-8')
    
    def _generate_cv_comparison_table(self, summary_results, comparison_file):
        """Génère un tableau comparatif des moyennes pour analyse facile"""
        # Préparer les données pour le tableau croisé
        data = []
        
        for model_type, inference_modes in summary_results.items():
            for inference_mode, files in inference_modes.items():
                for file_id, stats in files.items():
                    data.append({
                        'Model': model_type,
                        'Inference': inference_mode,
                        'File': file_id,
                        'Mean_Accuracy': stats['mean_accuracy'],
                        'Std_Accuracy': stats['std_accuracy']
                    })
        
        df = pd.DataFrame(data)
        
        # Créer un tableau croisé
        if not df.empty:
            pivot_table = df.pivot_table(
                values='Mean_Accuracy', 
                index=['Model', 'Inference'], 
                columns='File', 
                aggfunc='first'
            ).reset_index()
            
            pivot_table.to_csv(comparison_file, index=False, encoding='utf-8')
            print(f"Tableau comparatif des moyennes sauvegardé: {comparison_file}")
    
    def _generate_cv_text_report(self, report, text_file):
        """Génère un rapport texte lisible avec les résultats de validation croisée"""
        with open(text_file, 'w', encoding='utf-8') as f:
            f.write("=== RAPPORT D'EXPÉRIMENTATION POS TAGGING AVEC VALIDATION CROISÉE ===\n\n")
            f.write(f"Nom de l'expérience: {report['experiment_name']}\n")
            f.write(f"Date: {report['timestamp']}\n")
            f.write(f"Répertoire: {report['experiment_dir']}\n")
            f.write(f"Nombre de seeds: {report['n_seeds']}\n")
            f.write(f"Seeds utilisées: {report['seeds_used']}\n\n")
            
            f.write("MODÈLES ENTRÂINÉS:\n")
            for model in report['models_trained']:
                f.write(f"  - {model} ({report['n_seeds']} seeds)\n")
            
            f.write("\nRÉSULTATS MOYENS (moyenne ± écart-type):\n")
            for model_type, inference_modes in report['summary_results'].items():
                f.write(f"\n{model_type.upper()}:\n")
                for inference_mode, files in inference_modes.items():
                    f.write(f"  {inference_mode}:\n")
                    for file_id, stats in files.items():
                        mean_acc = stats['mean_accuracy']
                        std_acc = stats['std_accuracy']
                        f.write(f"    {file_id}: {mean_acc:.4f} ± {std_acc:.4f}\n")
            
            f.write(f"\nRapport détaillé sauvegardé dans: {text_file.replace('.txt', '.json')}\n")

def run_cross_validation_experiment(train_file, dev_file, files_to_tag, gold_files=None, 
                                  model_name="FacebookAI/xlm-roberta-large", n_seeds=5):
    """
    Fonction principale pour exécuter une expérience avec validation croisée
    """
    print("=== DÉBUT DE L'EXPÉRIMENTATION AVEC VALIDATION CROISÉE ===")
    print(f"Test de toutes les combinaisons avec {n_seeds} seeds par modèle")
    
    # Initialiser l'expérience
    experiment = POSExperimentWithCrossValidation(n_seeds=n_seeds)
    
    # Étape 1: Entraîner les modèles avec validation croisée
    print("\n" + "="*70)
    print("ÉTAPE 1: ENTRAÎNEMENT DES 3 MODÈLES AVEC VALIDATION CROISÉE")
    print("="*70)
    trained_models = experiment.train_models_with_cv(train_file, dev_file, model_name)
    
    # Étape 2: Tagger les fichiers avec toutes les combinaisons
    print("\n" + "="*70)
    print("ÉTAPE 2: TAGGAGE AVEC TOUTES LES COMBINAISONS")
    print("="*70)
    total_combinations = 3 * n_seeds * 3 * len(files_to_tag)
    print(f"Combinaisons testées: 3 modèles × {n_seeds} seeds × 3 inférences × {len(files_to_tag)} fichiers = {total_combinations}")
    tagging_results = experiment.tag_files_with_all_combinations(trained_models, files_to_tag, gold_files)
    
    # Étape 3: Évaluer l'accuracy et calculer les moyennes
    print("\n" + "="*70)
    print("ÉTAPE 3: ÉVALUATION ET CALCUL DES MOYENNES")
    print("="*70)
    detailed_results, summary_results = experiment.evaluate_accuracy_with_cv(tagging_results)
    
    # Étape 4: Générer le rapport
    print("\n" + "="*70)
    print("ÉTAPE 4: GÉNÉRATION DU RAPPORT")
    print("="*70)
    report_file = experiment.generate_cv_report(detailed_results, summary_results, trained_models, tagging_results)
    
    print(f"\n=== EXPÉRIMENTATION TERMINÉE ===")
    print(f"Total combinaisons testées: {total_combinations}")
    print(f"Rapport sauvegardé dans: {report_file}")
    
    return experiment, detailed_results, summary_results

# Exemple d'utilisation dans un notebook
if __name__ == "__main__":
    # Configuration de l'expérience
    config = {
        'train_file': "/mnt/PROJET_CAENNAIS/expe_parsing/data/gold/eaf/train/49e9a235-0ae6-4a70-9246-09e904d4fad4_gUPOS_train.conllu",
        'dev_file': "/mnt/PROJET_CAENNAIS/expe_parsing/data/gold/eaf/test/49e9a235-0ae6-4a70-9246-09e904d4fad4_gUPOS_test.conllu",
        'files_to_tag': {
            'eval_gold': "/mnt/PROJET_CAENNAIS/expe_parsing/data/gold/Eval_gTranscriptions_gUPOS.conllu",
            'test_gold': "/mnt/PROJET_CAENNAIS/expe_parsing/data/gold/eaf/test/49e9a235-0ae6-4a70-9246-09e904d4fad4_gUPOS_test.conllu"
        },
        'gold_files': {
            'eval_gold': "/mnt/PROJET_CAENNAIS/expe_parsing/data/gold/Eval_gTranscriptions_gUPOS.conllu",
            'test_gold': "/mnt/PROJET_CAENNAIS/expe_parsing/data/gold/eaf/test/49e9a235-0ae6-4a70-9246-09e904d4fad4_gUPOS_test.conllu"
        },
        'model_name': "FacebookAI/xlm-roberta-large",
        'n_seeds': 5
    }
    
    # Lancer l'expérience
    experiment, detailed_results, summary_results = run_cross_validation_experiment(**config)