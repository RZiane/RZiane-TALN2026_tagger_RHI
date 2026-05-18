#!/usr/bin/env python3
"""
Pipeline d'annotation automatique pour fichiers EAF
Convertit EAF -> CONLLU, tagge avec le modèle POS, puis réinjecte les annotations dans l'EAF
"""

import os
import sys
import argparse
import logging
import tempfile
import shutil
from pathlib import Path
import glob

# Ajouter les modules locaux au path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from eaf2conllu import eaf_to_conllu, inject_upos_tier_into_eaf
    from transformer_tagger_confscore import POSTagger
except ImportError as e:
    print(f"Erreur d'importation: {e}")
    print("Assurez-vous que eaf2conllu.py et transformers_tagger.py sont dans le même répertoire")
    sys.exit(1)

class EAFAnnotationPipeline:
    def __init__(self, model_path, output_dir, time_tolerance=2, inference_mode="sentence", 
                 batch_size=8, window_size=5, stride=2, window_tokens=30, stride_tokens=10,
                 intermediate_dir=None, with_confidence=False):
        """
        Initialise le pipeline d'annotation
        
        Args:
            model_path: Chemin vers le modèle POS entraîné
            output_dir: Répertoire de sortie pour les fichiers annotés
            time_tolerance: Tolérance temporelle pour la synchronisation
            inference_mode: Mode d'inférence pour le tagger
            batch_size: Taille des batches pour l'inférence
            window_size: Taille de fenêtre pour sentences_window mode
            stride: Stride pour sentences_window mode
            window_tokens: Taille de fenêtre pour token_window mode
            stride_tokens: Stride pour token_window mode
            intermediate_dir: Répertoire pour sauvegarder les fichiers intermédiaires
        """
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.time_tolerance = time_tolerance
        self.inference_mode = inference_mode
        self.batch_size = batch_size
        self.window_size = window_size
        self.stride = stride
        self.window_tokens = window_tokens
        self.stride_tokens = stride_tokens
        self.intermediate_dir = Path(intermediate_dir) if intermediate_dir else None
        self.with_confidence = with_confidence
        
        # Créer le répertoire de sortie
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Créer le répertoire intermédiaire si spécifié
        if self.intermediate_dir:
            self.intermediate_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialiser le tagger
        self.tagger = POSTagger(model_path)
        self.tagger.setup_logging()
        
        # Configuration du logging
        self.setup_logging()
        
        self.logger = logging.getLogger('EAFPipeline')
        
    def setup_logging(self):
        """Configure le logging pour le pipeline"""
        log_file = self.output_dir / "eaf_pipeline.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def process_single_eaf(self, eaf_path):
        """
        Traite un seul fichier EAF through the pipeline complet
        
        Args:
            eaf_path: Chemin vers le fichier EAF
        """
        eaf_path = Path(eaf_path)
        self.logger.info(f"Traitement du fichier: {eaf_path.name}")
        
        # Déterminer si on utilise un répertoire temporaire ou le répertoire intermédiaire
        if self.intermediate_dir:
            # Utiliser le répertoire intermédiaire spécifié
            temp_dir = self.intermediate_dir
            use_temp_dir = False
        else:
            # Créer un répertoire temporaire
            temp_dir_obj = tempfile.TemporaryDirectory()
            temp_dir = Path(temp_dir_obj.name)
            use_temp_dir = True
        
        try:
            # Étape 1: Conversion EAF -> CONLLU
            self.logger.info("Étape 1: Conversion EAF -> CONLLU")
            conllu_intermediate = temp_dir / f"{eaf_path.stem}_intermediate.conllu"
            eaf_to_conllu(str(eaf_path), str(conllu_intermediate), sentence_segmentation=True)
            
            if not conllu_intermediate.exists():
                self.logger.error(f"Échec de la conversion EAF -> CONLLU pour {eaf_path.name}")
                return False
            
            # Étape 2: Annotation POS avec le modèle
            self.logger.info("Étape 2: Annotation POS")
            conllu_annotated = temp_dir / f"{eaf_path.stem}.conllu"
            
            # Passer tous les paramètres au tagger
            self.tagger.tag_conllu_file(
                input_conllu_path=str(conllu_intermediate),
                output_conllu_path=str(conllu_annotated),
                inference_mode=self.inference_mode,
                batch_size=self.batch_size,
                window_size=self.window_size,
                stride=self.stride,
                window_tokens=self.window_tokens,
                stride_tokens=self.stride_tokens,
                with_confidence=self.with_confidence
            )
            
            if not conllu_annotated.exists():
                self.logger.error(f"Échec de l'annotation POS pour {eaf_path.name}")
                return False
            
            # Étape 3: Synchronisation CONLLU -> EAF
            self.logger.info("Étape 3: Synchronisation vers EAF")
            eaf_output = self.output_dir / f"{eaf_path.stem}.eaf"
            inject_upos_tier_into_eaf(
                eaf_path=str(eaf_path),
                conllu_path=str(conllu_annotated),
                output_eaf=str(eaf_output),
                time_tolerance=self.time_tolerance
            )
            
            if eaf_output.exists():
                self.logger.info(f"Fichier annoté créé: {eaf_output}")
                
                # Si on utilise un répertoire temporaire, on peut le nettoyer
                # Si on utilise le répertoire intermédiaire, les fichiers restent
                if use_temp_dir:
                    self.logger.info("Fichiers intermédiaires sauvegardés dans le répertoire temporaire (seront supprimés)")
                else:
                    self.logger.info(f"Fichiers intermédiaires sauvegardés dans: {self.intermediate_dir}")
                
                return True
            else:
                self.logger.error(f"Échec de la création du fichier EAF annoté: {eaf_output}")
                return False
                
        except Exception as e:
            self.logger.error(f"Erreur lors du traitement de {eaf_path.name}: {e}")
            return False
        # finally:
        #     # Nettoyer le répertoire temporaire si on l'a créé
        #     if use_temp_dir:
        #         temp_dir_obj.cleanup()
    
    def process_directory(self, input_dir, file_pattern="*.eaf"):
        """
        Traite tous les fichiers EAF d'un répertoire
        
        Args:
            input_dir: Répertoire contenant les fichiers EAF
            file_pattern: Pattern pour sélectionner les fichiers EAF
        """
        input_path = Path(input_dir)
        
        if not input_path.exists():
            self.logger.error(f"Le répertoire {input_dir} n'existe pas")
            return
        
        # Rechercher les fichiers EAF
        eaf_files = list(input_path.glob(file_pattern))
        
        if not eaf_files:
            self.logger.warning(f"Aucun fichier EAF trouvé dans {input_dir} avec le pattern {file_pattern}")
            return
        
        self.logger.info(f"Trouvé {len(eaf_files)} fichiers EAF à traiter")
        
        # Statistiques
        successful = 0
        failed = 0
        
        # Traiter chaque fichier
        for eaf_file in eaf_files:
            self.logger.info("=" * 60)
            self.logger.info(f"Début du traitement: {eaf_file.name}")
            
            if self.process_single_eaf(eaf_file):
                successful += 1
                self.logger.info(f"✓ Succès: {eaf_file.name}")
            else:
                failed += 1
                self.logger.error(f"✗ Échec: {eaf_file.name}")
            
            self.logger.info("=" * 60)
        
        # Rapport final
        self.logger.info("=== RAPPORT FINAL ===")
        self.logger.info(f"Fichiers traités avec succès: {successful}")
        self.logger.info(f"Fichiers en échec: {failed}")
        self.logger.info(f"Taux de réussite: {successful/len(eaf_files)*100:.1f}%")
        
        if failed > 0:
            self.logger.warning(f"{failed} fichiers n'ont pas pu être traités. Consultez les logs pour plus de détails.")

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline d'annotation automatique pour fichiers EAF",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        Exemples d'utilisation:
        
        # Traiter un seul fichier EAF
        python eaf_pipeline.py single --input /chemin/vers/fichier.eaf --model /chemin/vers/modele --output /sortie
        
        # Traiter un répertoire complet
        python eaf_pipeline.py batch --input /chemin/vers/eaf --model /chemin/vers/modele --output /sortie
        
        # Avec des options avancées pour token_window et répertoire intermédiaire
        python eaf_pipeline.py batch --input /chemin/vers/eaf --model /chemin/vers/modele --output /sortie \\
            --inference-mode token_window --batch-size 16 --window-tokens 30 --stride-tokens 10 \\
            --intermediate-dir /chemin/vers/intermediaires
        
        # Avec des options avancées pour sentences_window
        python eaf_pipeline.py batch --input /chemin/vers/eaf --model /chemin/vers/modele --output /sortie \\
            --inference-mode sentences_window --batch-size 8 --window-size 5 --stride 2
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commande à exécuter')
    
    # Parser pour le traitement d'un seul fichier
    single_parser = subparsers.add_parser('single', help='Traiter un seul fichier EAF')
    single_parser.add_argument('--input', required=True, help='Fichier EAF à traiter')
    single_parser.add_argument('--model', required=True, help='Chemin vers le modèle POS entraîné')
    single_parser.add_argument('--output', required=True, help='Répertoire de sortie')
    
    # Parser pour le traitement par lot
    batch_parser = subparsers.add_parser('batch', help='Traiter tous les fichiers EAF d\'un répertoire')
    batch_parser.add_argument('--input', required=True, help='Répertoire contenant les fichiers EAF')
    batch_parser.add_argument('--model', required=True, help='Chemin vers le modèle POS entraîné')
    batch_parser.add_argument('--output', required=True, help='Répertoire de sortie')
    batch_parser.add_argument('--pattern', default='*.eaf', help='Pattern pour sélectionner les fichiers EAF (défaut: *.eaf)')
    
    # Arguments optionnels communs
    for subparser in [single_parser, batch_parser]:
        subparser.add_argument('--time-tolerance', type=int, default=2, 
                             help='Tolérance temporelle en ms pour la synchronisation (défaut: 2)')
        subparser.add_argument('--inference-mode', default='sentence',
                             choices=['sentence', 'sentences_window', 'token_window'],
                             help='Mode d\'inférence pour le tagger POS (défaut: sentence)')
        subparser.add_argument('--batch-size', type=int, default=8,
                             help='Taille des batches pour l\'inférence (défaut: 8)')
        subparser.add_argument('--intermediate-dir', 
                             help='Répertoire pour sauvegarder les fichiers CONLLU intermédiaires')
        
        # Paramètres pour sentences_window mode
        subparser.add_argument('--window-size', type=int, default=5,
                             help='Taille de fenêtre pour sentences_window mode (défaut: 5)')
        subparser.add_argument('--stride', type=int, default=2,
                             help='Stride pour sentences_window mode (défaut: 2)')
        
        # Paramètres pour token_window mode
        subparser.add_argument('--window-tokens', type=int, default=30,
                             help='Taille de fenêtre pour token_window mode (défaut: 30)')
        subparser.add_argument('--stride-tokens', type=int, default=10,
                             help='Stride pour token_window mode (défaut: 10)')
        
        # Parametre pour score de confience
        subparser.add_argument("--with-confidence", action="store_true", 
                       help="Calculer et inclure les scores de confiance")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        # Initialiser le pipeline avec tous les paramètres
        pipeline = EAFAnnotationPipeline(
            model_path=args.model,
            output_dir=args.output,
            time_tolerance=args.time_tolerance,
            inference_mode=args.inference_mode,
            batch_size=args.batch_size,
            window_size=args.window_size,
            stride=args.stride,
            window_tokens=args.window_tokens,
            stride_tokens=args.stride_tokens,
            intermediate_dir=args.intermediate_dir,
            with_confidence=args.with_confidence
        )
        
        # Exécuter la commande demandée
        if args.command == 'single':
            pipeline.logger.info(f"Début du traitement du fichier: {args.input}")
            success = pipeline.process_single_eaf(eaf_path=args.input)
            
            if success:
                pipeline.logger.info("Traitement terminé avec succès")
            else:
                pipeline.logger.error("Échec du traitement")
                sys.exit(1)
                
        elif args.command == 'batch':
            pipeline.logger.info(f"Début du traitement du répertoire: {args.input}")
            pipeline.process_directory(
                input_dir=args.input,
                file_pattern=args.pattern
            )
        
    except Exception as e:
        logging.error(f"Erreur critique dans le pipeline: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()