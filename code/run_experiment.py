import os
import sys
import json
import subprocess
from datetime import datetime
import pandas as pd
import conllu
from transformers_tagger import POSTagger
import torch, gc

class POSExperiment:
    def __init__(self, base_output_dir="experiments"):
        self.base_output_dir = base_output_dir
        self.experiment_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_dir = os.path.join(base_output_dir, self.experiment_name)
        
        # Créer la structure de dossiers
        self._create_directory_structure()
        
    def _create_directory_structure(self):
        """Crée la structure de dossiers pour l'expérience"""
        directories = {
            'models': ['basic', 'sentences_window', 'token_window'],
            'tagged': ['basic', 'sentences_window', 'token_window'],
            'results': [],
            'logs': []
        }
        
        for main_dir, sub_dirs in directories.items():
            main_path = os.path.join(self.experiment_dir, main_dir)
            os.makedirs(main_path, exist_ok=True)
            
            for sub_dir in sub_dirs:
                sub_path = os.path.join(main_path, sub_dir)
                os.makedirs(sub_path, exist_ok=True)
    
    def train_models(self, train_file, dev_file, model_name="FacebookAI/xlm-roberta-large", 
                    training_params=None):
        """
        Entraîne les 3 modèles (basic, sentences_window, token_window)
        """
        torch.cuda.empty_cache()
        gc.collect()

        if training_params is None:
            training_params = {
                'learning_rate': 2e-5,
                'batch_size': 8,
                'epochs': 3,
                'weight_decay': 0.01,
                'warmup_steps': 500,
                'patience': 3
            }
        
        models_config = {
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
            'token_window': {
                'mode': 'token_window',
                'window_size': None,
                'stride': None,
                'window_tokens': 30,
                'stride_tokens': 10
            }
        }
        
        trained_models = {}
        
        for model_type, config in models_config.items():
            print(f"\n=== ENTRAÎNEMENT DU MODÈLE {model_type.upper()} ===")
            
            output_dir = os.path.join("/mnt/PROJET_CAENNAIS/expe_parsing/expe_transformers_tagger_3ep", 'models', model_type)
            
            # Construire la commande d'entraînement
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
            
            # Exécuter l'entraînement
            try:
                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                print(f"Entraînement {model_type} terminé avec succès")
                trained_models[model_type] = output_dir
                
                # Sauvegarder les logs
                log_file = os.path.join(self.experiment_dir, 'logs', f'train_{model_type}.log')
                with open(log_file, 'w', encoding='utf-8') as f:
                    f.write(result.stdout)
                    if result.stderr:
                        f.write("\n=== STDERR ===\n")
                        f.write(result.stderr)
                        
            except subprocess.CalledProcessError as e:
                print(f"Erreur lors de l'entraînement {model_type}: {e}")
                print(f"Stdout: {e.stdout}")
                print(f"Stderr: {e.stderr}")
        
        return trained_models
    
    def tag_files_with_all_inference_modes(self, models, files_to_tag, gold_files=None):
        """
        Tague les fichiers avec toutes les combinaisons modèle/inférence
        """
        tagging_results = {}
        
        inference_modes = {
            'sentence': {'batch_size': 8},
            'sentences_window': {'batch_size': 8, 'window_size': 5, 'stride': 2},
            'token_window': {'batch_size': 8, 'window_tokens': 30, 'stride_tokens': 10}
        }
        
        for model_type, model_path in models.items():
            print(f"\n=== TAGGING AVEC LE MODÈLE {model_type.upper()} ===")
            
            model_results = {}
            
            for inference_mode, inference_params in inference_modes.items():
                print(f"\n  Mode d'inférence: {inference_mode}")
                
                inference_results = {}
                
                for file_id, input_file in files_to_tag.items():
                    print(f"    Taggage du fichier: {input_file}")
                    torch.cuda.empty_cache()
                    gc.collect()
                    
                    # Nom du fichier de sortie avec modèle ET mode d'inférence
                    input_basename = os.path.basename(input_file)
                    output_filename = f"{model_type}_{inference_mode}_{input_basename}"
                    output_file = os.path.join(self.experiment_dir, 'tagged', model_type, output_filename)
                    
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
                        print(f"    Tagging de {input_basename} terminé")
                        
                        inference_results[file_id] = {
                            'input_file': input_file,
                            'output_file': output_file,
                            'gold_file': gold_files.get(file_id) if gold_files else None
                        }
                        
                        # Sauvegarder les logs
                        log_file = os.path.join(self.experiment_dir, 'logs', f'tag_{model_type}_{inference_mode}_{file_id}.log')
                        with open(log_file, 'w', encoding='utf-8') as f:
                            f.write(result.stdout)
                            if result.stderr:
                                f.write("\n=== STDERR ===\n")
                                f.write(result.stderr)
                                
                    except subprocess.CalledProcessError as e:
                        print(f"    Erreur lors du tagging {file_id}: {e}")
                        print(f"    Stdout: {e.stdout}")
                        print(f"    Stderr: {e.stderr}")
                
                model_results[inference_mode] = inference_results
            
            tagging_results[model_type] = model_results
        
        return tagging_results
    
    def evaluate_accuracy(self, tagging_results):
        """
        Évalue l'accuracy de toutes les combinaisons modèle/inférence/fichier
        """
        evaluation_results = {}
        
        for model_type, inference_modes in tagging_results.items():
            print(f"\n=== ÉVALUATION DU MODÈLE {model_type.upper()} ===")
            
            model_results = {}
            
            for inference_mode, files in inference_modes.items():
                print(f"\n  Mode d'inférence: {inference_mode}")
                
                inference_results = {}
                
                for file_id, file_info in files.items():
                    if file_info['gold_file']:
                        print(f"    Évaluation du fichier: {file_info['output_file']}")
                        
                        accuracy = self._compute_accuracy(file_info['output_file'], file_info['gold_file'])
                        
                        inference_results[file_id] = {
                            'tagged_file': file_info['output_file'],
                            'gold_file': file_info['gold_file'],
                            'accuracy': accuracy
                        }
                        
                        print(f"    Accuracy: {accuracy:.4f}")
                    else:
                        print(f"    Pas de fichier gold pour {file_id}, évaluation ignorée")
                        inference_results[file_id] = {
                            'tagged_file': file_info['output_file'],
                            'gold_file': None,
                            'accuracy': None
                        }
                
                model_results[inference_mode] = inference_results
            
            evaluation_results[model_type] = model_results
        
        return evaluation_results
    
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
    
    def generate_report(self, evaluation_results, trained_models, tagging_results):
        """
        Génère un rapport complet de l'expérience avec toutes les combinaisons
        """
        report = {
            'experiment_name': self.experiment_name,
            'experiment_dir': self.experiment_dir,
            'timestamp': datetime.now().isoformat(),
            'models_trained': list(trained_models.keys()),
            'results': evaluation_results,
            'file_mappings': tagging_results
        }
        
        # Sauvegarder le rapport JSON
        report_file = os.path.join(self.experiment_dir, 'results', 'experiment_report.json')
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # Générer un rapport CSV
        self._generate_csv_report(evaluation_results, report_file.replace('.json', '.csv'))
        
        # Générer un rapport texte lisible
        self._generate_text_report(report, report_file.replace('.json', '.txt'))
        
        # Générer un tableau comparatif
        self._generate_comparison_table(evaluation_results, report_file.replace('.json', '_comparison.csv'))
        
        return report_file
    
    def _generate_csv_report(self, evaluation_results, csv_file):
        """Génère un rapport au format CSV avec toutes les combinaisons"""
        rows = []
        
        for model_type, inference_modes in evaluation_results.items():
            for inference_mode, files in inference_modes.items():
                for file_id, file_info in files.items():
                    rows.append({
                        'model_type': model_type,
                        'inference_mode': inference_mode,
                        'file_id': file_id,
                        'accuracy': file_info['accuracy'],
                        'tagged_file': file_info['tagged_file'],
                        'gold_file': file_info['gold_file']
                    })
        
        df = pd.DataFrame(rows)
        df.to_csv(csv_file, index=False, encoding='utf-8')
    
    def _generate_comparison_table(self, evaluation_results, comparison_file):
        """Génère un tableau comparatif pour analyse facile"""
        # Préparer les données pour le tableau croisé
        data = []
        
        for model_type, inference_modes in evaluation_results.items():
            for inference_mode, files in inference_modes.items():
                for file_id, file_info in files.items():
                    if file_info['accuracy'] is not None:
                        data.append({
                            'Model': model_type,
                            'Inference': inference_mode,
                            'File': file_id,
                            'Accuracy': file_info['accuracy']
                        })
        
        df = pd.DataFrame(data)
        
        # Créer un tableau croisé
        if not df.empty:
            pivot_table = df.pivot_table(
                values='Accuracy', 
                index=['Model', 'Inference'], 
                columns='File', 
                aggfunc='first'
            ).reset_index()
            
            pivot_table.to_csv(comparison_file, index=False, encoding='utf-8')
            print(f"Tableau comparatif sauvegardé: {comparison_file}")
    
    def _generate_text_report(self, report, text_file):
        """Génère un rapport texte lisible avec toutes les combinaisons"""
        with open(text_file, 'w', encoding='utf-8') as f:
            f.write("=== RAPPORT D'EXPÉRIMENTATION POS TAGGING ===\n\n")
            f.write(f"Nom de l'expérience: {report['experiment_name']}\n")
            f.write(f"Date: {report['timestamp']}\n")
            f.write(f"Répertoire: {report['experiment_dir']}\n\n")
            
            f.write("MODÈLES ENTRÂINÉS:\n")
            for model in report['models_trained']:
                f.write(f"  - {model}\n")
            
            f.write("\nRÉSULTATS D'ÉVALUATION (toutes combinaisons):\n")
            for model_type, inference_modes in report['results'].items():
                f.write(f"\n{model_type.upper()}:\n")
                for inference_mode, files in inference_modes.items():
                    f.write(f"  {inference_mode}:\n")
                    for file_id, file_info in files.items():
                        accuracy = file_info['accuracy']
                        if accuracy is not None:
                            f.write(f"    {file_id}: {accuracy:.4f}\n")
                        else:
                            f.write(f"    {file_id}: Non évalué (pas de fichier gold)\n")
            
            f.write(f"\nRapport détaillé sauvegardé dans: {text_file.replace('.txt', '.json')}\n")

def run_comprehensive_experiment(train_file, dev_file, files_to_tag, gold_files=None, model_name="FacebookAI/xlm-roberta-large"):
    """
    Fonction principale pour exécuter une expérience complète avec toutes les combinaisons
    """
    print("=== DÉBUT DE L'EXPÉRIMENTATION COMPLÈTE ===")
    print("Test de toutes les combinaisons entraînement/inférence")
    
    # Initialiser l'expérience
    experiment = POSExperiment()
    
    # Étape 1: Entraîner les modèles
    print("\n" + "="*60)
    print("ÉTAPE 1: ENTRAÎNEMENT DES 3 MODÈLES")
    print("="*60)
    trained_models = experiment.train_models(train_file, dev_file, model_name)
    
    # Étape 2: Tagger les fichiers avec toutes les combinaisons
    print("\n" + "="*60)
    print("ÉTAPE 2: TAGGAGE AVEC TOUTES LES COMBINAISONS")
    print("="*60)
    print("Combinaisons testées: 3 modèles × 3 modes d'inférence × fichiers")
    tagging_results = experiment.tag_files_with_all_inference_modes(trained_models, files_to_tag, gold_files)
    
    # Étape 3: Évaluer l'accuracy
    print("\n" + "="*60)
    print("ÉTAPE 3: ÉVALUATION DE L'ACCURACY")
    print("="*60)
    evaluation_results = experiment.evaluate_accuracy(tagging_results)
    
    # Étape 4: Générer le rapport
    print("\n" + "="*60)
    print("ÉTAPE 4: GÉNÉRATION DU RAPPORT")
    print("="*60)
    report_file = experiment.generate_report(evaluation_results, trained_models, tagging_results)
    
    print(f"\n=== EXPÉRIMENTATION TERMINÉE ===")
    print(f"Total combinaisons testées: 3 modèles × 3 inférences × {len(files_to_tag)} fichiers = {3 * 3 * len(files_to_tag)}")
    print(f"Rapport sauvegardé dans: {report_file}")
    
    return experiment, evaluation_results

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
        'model_name': "FacebookAI/xlm-roberta-large"
    }
    
    # Lancer l'expérience
    experiment, results = run_comprehensive_experiment(**config)