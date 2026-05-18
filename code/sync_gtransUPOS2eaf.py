#!/usr/bin/env python3
"""
Script de matching CONLLU-EAF avec création de tier edit
Version finale corrigée
"""

from conllu import parse_incr
from speach import elan
import os
import re
import argparse
import sys
from pathlib import Path

def parse_source_metadata(source_string):
    """
    Parse la métadonnée source pour extraire:
    - nom du fichier EAF
    - timecode de début
    - timecode de fin
    """
    match = re.match(r"(.+)__(\d+)__(\d+)", source_string)
    if match:
        eaf_filename = match.group(1)
        start_time = int(match.group(2))
        end_time = int(match.group(3))
        return eaf_filename, start_time, end_time
    return None, None, None

def ensure_edit_tier(eaf, speaker_tier_id):
    """
    Crée ou récupère le tier edit pour un locuteur
    Le tier edit dépend du tier speaker (phrase)
    """
    # Le tier edit aura l'ID: annot@SPEAKER_XX
    edit_tier_id = f"annot@{speaker_tier_id}"
    
    # Vérifier si le tier existe déjà
    for tier in eaf.tiers():
        if tier.ID == edit_tier_id:
            return tier
    
    # Trouver le tier parent (SPEAKER_XX)
    parent_tier = None
    for tier in eaf.tiers():
        if tier.ID == speaker_tier_id:
            parent_tier = tier
            break
    
    if not parent_tier:
        print(f"    ⚠ Tier parent {speaker_tier_id} non trouvé")
        return None
    
    # Créer le type linguistique pour edit s'il n'existe pas
    edit_ling_type = "annot_type"
    ling_type_exists = False
    
    for lt in eaf.linguistic_types:
        if lt.linguistic_type_id == edit_ling_type:
            ling_type_exists = True
            break
    
    if not ling_type_exists:
        try:
            eaf.new_linguistic_type(edit_ling_type, constraints="Included_In")
        except Exception as e:
            print(f"    ✗ Erreur création type linguistique: {e}")
            return None
    
    # Créer le nouveau tier edit
    try:
        edit_tier = eaf.new_tier(
            tier_id=edit_tier_id,
            type_id=edit_ling_type,
            parent_id=speaker_tier_id
        )
        print(f"    ✓ Tier edit créé: {edit_tier_id}")
        return edit_tier
    except Exception as e:
        print(f"    ✗ Erreur création tier edit: {e}")
        return None

def find_matching_phrase_annotation(eaf, start_time, end_time, time_tolerance=100):
    """
    Trouve l'annotation de phrase qui correspond aux timecodes
    Recherche dans les tiers SPEAKER_XX
    """
    candidate_annotations = []
    
    # Chercher dans tous les tiers SPEAKER_XX
    for tier in eaf.tiers():
        if re.match(r"SPEAKER_\d+", tier.ID):
            for annotation in tier.annotations:
                if annotation.from_ts and annotation.to_ts:
                    ann_start = int(annotation.from_ts.value)
                    ann_end = int(annotation.to_ts.value)
                    
                    # Vérifier le chevauchement temporel
                    overlap = max(0, min(ann_end, end_time) - max(ann_start, start_time))
                    if overlap > 0:  # Il y a chevauchement
                        candidate_annotations.append({
                            'annotation': annotation,
                            'tier': tier,
                            'start': ann_start,
                            'end': ann_end,
                            'overlap': overlap
                        })
    
    if not candidate_annotations:
        return None, None
    
    # Prendre l'annotation avec le plus grand chevauchement
    best_match = max(candidate_annotations, key=lambda x: x['overlap'])
    return best_match['annotation'], best_match['tier']

def match_conllu_to_eaf(conllu_path, eaf_directory, output_directory, time_tolerance=100):
    """
    Fait le matching des phrases CONLLU avec les annotations EAF
    et crée les tiers edit correspondants
    """
    
    # Créer le répertoire de sortie
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Stocker les données par fichier EAF
    eaf_data = {}
    
    print(f"Chargement du fichier CONLLU: {conllu_path}")
    
    # Première passe: collecter toutes les phrases CONLLU organisées par fichier EAF
    with open(conllu_path, "r", encoding="utf-8") as fin:
        for sent_idx, tokenlist in enumerate(parse_incr(fin), 1):
            source = tokenlist.metadata.get("source", "")
            sent_id = tokenlist.metadata.get("sent_id", f"sentence_{sent_idx}")
            text = tokenlist.metadata.get("text", "")
            
            if not source:
                print(f"Avertissement: Pas de métadonnée 'source' pour la phrase {sent_id}")
                continue
            
            # Parser la métadonnée source
            eaf_filename, phrase_start, phrase_end = parse_source_metadata(source)
            
            if not eaf_filename or phrase_start is None or phrase_end is None:
                print(f"Avertissement: Format de source non reconnu: '{source}' pour la phrase {sent_id}")
                continue
            
            # Ajouter .eaf si absent
            if not eaf_filename.endswith('.eaf'):
                eaf_filename += '.eaf'
            
            # Chemin complet vers le fichier EAF
            eaf_file_path = Path(eaf_directory) / eaf_filename
            
            if not eaf_file_path.exists():
                print(f"Avertissement: Fichier EAF non trouvé: {eaf_file_path}")
                continue
            
            # Initialiser les données pour ce fichier EAF si nécessaire
            if eaf_file_path not in eaf_data:
                eaf_data[eaf_file_path] = []
            
            # Ajouter la phrase aux données de l'EAF
            eaf_data[eaf_file_path].append({
                'sent_id': sent_id,
                'source': source,
                'text': text,
                'phrase_start': phrase_start,
                'phrase_end': phrase_end
            })
    
    print(f"Trouvé {len(eaf_data)} fichiers EAF à traiter")
    
    # Traiter chaque fichier EAF
    for eaf_path, sentences in eaf_data.items():
        print(f"\nTraitement du fichier EAF: {eaf_path.name}")
        print(f"Nombre de phrases à matcher: {len(sentences)}")
        
        try:
            # Charger le fichier EAF
            eaf = elan.read_eaf(str(eaf_path))
            
            # Compteurs pour les statistiques
            matched_count = 0
            created_edit_count = 0
            
            # Pour chaque phrase CONLLU
            for sentence in sentences:
                sent_id = sentence['sent_id']
                phrase_start = sentence['phrase_start']
                phrase_end = sentence['phrase_end']
                text = sentence['text']
                
                print(f"  Phrase: {sent_id} ({phrase_start}-{phrase_end}ms)")
                print(f"  Texte: '{text}'")
                
                # Trouver l'annotation de phrase correspondante dans l'EAF
                phrase_annotation, speaker_tier = find_matching_phrase_annotation(
                    eaf, phrase_start, phrase_end, time_tolerance
                )
                
                if not phrase_annotation:
                    print(f"    ⚠ Aucune annotation de phrase trouvée dans la plage temporelle")
                    continue
                
                print(f"    ✓ Annotation trouvée dans {speaker_tier.ID}")
                
                # S'assurer que le tier edit existe
                edit_tier = ensure_edit_tier(eaf, speaker_tier.ID)
                
                if not edit_tier:
                    print(f"    ✗ Impossible de créer/récupérer le tier edit")
                    continue
                
                # Vérifier si une annotation edit existe déjà pour cette phrase
                existing_edit = False
                for edit_annotation in edit_tier.annotations:
                    if (edit_annotation.from_ts and edit_annotation.to_ts and
                        edit_annotation.from_ts.value == phrase_annotation.from_ts.value and
                        edit_annotation.to_ts.value == phrase_annotation.to_ts.value):
                        existing_edit = True
                        break
                
                if existing_edit:
                    print(f"    ⚠ Annotation edit existe déjà")
                    continue
                
                # Créer l'annotation edit avec les mêmes timecodes que la phrase
                try:
                    edit_tier.new_annotation(
                        "edit",
                        phrase_annotation.from_ts.value,
                        phrase_annotation.to_ts.value,
                        ann_ref_id=phrase_annotation.ID
                    )
                    created_edit_count += 1
                    print(f"    ✓ Annotation 'edit' créée dans {edit_tier.ID}")
                    matched_count += 1
                    
                except Exception as e:
                    print(f"    ✗ Erreur création annotation edit: {e}")
            
            # Sauvegarder le fichier EAF modifié
            if matched_count > 0:
                output_file = output_path / f"{eaf_path.stem}_matched.eaf"
                eaf.save(str(output_file))
                print(f"✓ Fichier EAF sauvegardé: {output_file}")
                print(f"  - Phrases matchées: {matched_count}")
                print(f"  - Annotations edit créées: {created_edit_count}")
            else:
                print(f"ℹ Aucune phrase matchée, fichier non sauvegardé")
            
        except Exception as e:
            print(f"✗ Erreur lors du traitement de {eaf_path.name}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n=== MATCHING TERMINÉ ===")
    print(f"Fichiers EAF modifiés sauvegardés dans: {output_directory}")

def main():
    parser = argparse.ArgumentParser(
        description="Matching des phrases CONLLU avec les annotations EAF et création de tier edit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  
  # Matching simple
  python match_conllu_eaf.py --conllu phrases.conllu --eaf-dir /chemin/vers/eaf --output /sortie
  
  # Avec tolérance temporelle augmentée
  python match_conllu_eaf.py --conllu phrases.conllu --eaf-dir /chemin/vers/eaf --output /sortie --tolerance 200
        """
    )
    
    parser.add_argument('--conllu', required=True, help='Fichier CONLLU contenant les phrases')
    parser.add_argument('--eaf-dir', required=True, help='Répertoire contenant les fichiers EAF originaux')
    parser.add_argument('--output', required=True, help='Répertoire de sortie pour les EAF modifiés')
    parser.add_argument('--tolerance', type=int, default=100, 
                       help='Tolérance temporelle en ms pour la correspondance (défaut: 100)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.conllu):
        print(f"Erreur: Le fichier CONLLU {args.conllu} n'existe pas")
        sys.exit(1)
    
    if not os.path.exists(args.eaf_dir):
        print(f"Erreur: Le répertoire EAF {args.eaf_dir} n'existe pas")
        sys.exit(1)
    
    try:
        match_conllu_to_eaf(
            conllu_path=args.conllu,
            eaf_directory=args.eaf_dir,
            output_directory=args.output,
            time_tolerance=args.tolerance
        )
    except Exception as e:
        print(f"Erreur critique: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()