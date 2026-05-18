#!/usr/bin/env python3
"""
Module de conversion entre fichiers EAF (ELAN) et CONLLU.
Utilise speach pour toutes les opérations, avec création manuelle du vocabulaire contrôlé.
"""

from conllu import parse_incr, TokenList
from speach import elan
import os
import re
import argparse
import sys
import xml.etree.ElementTree as ET
import uuid
from pathlib import Path

def add_controlled_vocabulary_directly(eaf_path, cv_id, entries):
    """Ajoute un vocabulaire contrôlé en manipulant directement le XML - Version corrigée"""
    try:
        # Parser le fichier EAF
        tree = ET.parse(eaf_path)
        root = tree.getroot()
        
        # Vérifier si le vocabulaire contrôlé existe déjà
        existing_cv = root.find(f".//CONTROLLED_VOCABULARY[@CV_ID='{cv_id}']")
        if existing_cv is not None:
            # Le vocabulaire existe déjà, on le supprime pour le recréer
            root.remove(existing_cv)
        
        # Créer l'élément CONTROLLED_VOCABULARY exactement comme dans l'exemple
        cv_elem = ET.Element('CONTROLLED_VOCABULARY')
        cv_elem.set('CV_ID', cv_id)
        
        # Ajouter la description vide comme dans l'exemple
        description_elem = ET.SubElement(cv_elem, 'DESCRIPTION')
        description_elem.set('LANG_REF', 'und')
        # Pas de texte dans la description comme dans l'exemple
        
        # Ajouter les entrées avec des UUID comme dans l'exemple
        for entry_value in entries:
            if entry_value == "_":  # On skip "_" car pas dans votre exemple
                continue
                
            entry_id = f"cveid_{uuid.uuid4()}"  # UUID comme dans l'exemple
            entry_elem = ET.SubElement(cv_elem, 'CV_ENTRY_ML')
            entry_elem.set('CVE_ID', entry_id)
            
            value_elem = ET.SubElement(entry_elem, 'CVE_VALUE')
            value_elem.set('LANG_REF', 'und')
            # Pas de DESCRIPTION dans CVE_VALUE comme dans votre exemple
            value_elem.text = entry_value
        
        # Trouver la bonne position pour insérer - après les LINGUISTIC_TYPE
        linguistic_types = root.findall('.//LINGUISTIC_TYPE')
        if linguistic_types:
            last_ling_type = linguistic_types[-1]
            # Insérer après le dernier LINGUISTIC_TYPE
            index = list(root).index(last_ling_type) + 1
            root.insert(index, cv_elem)
        else:
            # Fallback: ajouter à la fin
            root.append(cv_elem)
        
        # Sauvegarder avec la même mise en forme
        tree.write(eaf_path, encoding='utf-8', xml_declaration=True)
        print(f"Vocabulaire contrôlé ajouté avec format correct dans: {eaf_path}")
        return True
        
    except Exception as e:
        print(f"Erreur lors de l'ajout direct du vocabulaire: {e}")
        import traceback
        traceback.print_exc()
        return False
    
def replace_speaker_in_eaf(eaf_path, output_eaf, old_speaker="00", new_speaker="00"):
    """
    Remplace toutes les occurrences d'un code speaker dans un fichier EAF.
    """
    try:
        with open(eaf_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Remplacer toutes les occurrences du speaker
        old_pattern = f"SPEAKER_{old_speaker}"
        new_pattern = f"SPEAKER_{new_speaker}"
        
        content_modified = content.replace(old_pattern, new_pattern)
        
        with open(output_eaf, 'w', encoding='utf-8') as f:
            f.write(content_modified)
        
        print(f"Remplacement réussi: {old_pattern} -> {new_pattern} dans {output_eaf}")
        return True
        
    except Exception as e:
        print(f"Erreur lors du remplacement des speakers: {e}")
        return False

def inject_upos_tier_into_eaf(eaf_path, conllu_path, output_eaf, time_tolerance=0):
    """
    Synchronise les POS et scores de confiance d'un fichier CONLLU vers un fichier EAF.
    """
    # Remplacer les speakers dans l'EAF
    eaf_path_trmt = Path(eaf_path)
    filename = eaf_path_trmt.stem
    temp_eaf_path = eaf_path + ".temp"
    if not replace_speaker_in_eaf(eaf_path, temp_eaf_path, "00", "00"):
        temp_eaf_path = eaf_path
    
    # Charger l'EAF
    eaf = elan.read_eaf(temp_eaf_path)
    
    # Nettoyer le fichier temporaire
    if temp_eaf_path != eaf_path and os.path.exists(temp_eaf_path):
        os.remove(temp_eaf_path)
    
    # Types linguistiques
    upos_ling_type = "anno_UPOS"
    confidence_ling_type = "confidence_UPOS"
    cv_id = "UPOS_CV"
    
    upos_vocabulary = [
        "ADJ", "ADP", "PUNCT", "ADV", "AUX", "SYM", "INTJ", "CCONJ", 
        "X", "NOUN", "DET", "PROPN", "NUM", "VERB", "PART", "PRON", "SCONJ", "_"
    ]
    
    # Créer les types linguistiques si nécessaire
    if upos_ling_type not in [lt.linguistic_type_id for lt in eaf.linguistic_types]:
        eaf.new_linguistic_type(upos_ling_type, constraints="Included_In", vocab_id=cv_id)
    
    if confidence_ling_type not in [lt.linguistic_type_id for lt in eaf.linguistic_types]:
        eaf.new_linguistic_type(confidence_ling_type, constraints="Symbolic_Association")
    
    # Lire les données CONLLU
    conllu_data = {}
    with open(conllu_path, "r", encoding="utf-8") as fin:
        for tokenlist in parse_incr(fin):
            speaker = str(tokenlist.metadata.get("speaker", ""))
            if not speaker:
                continue
                
            # Remplacer "00" par "100"
            if speaker == "00":
                speaker = "00"
                
            if speaker not in conllu_data:
                conllu_data[speaker] = []
                
            for token in tokenlist:
                if token["id"] is None or token["form"] is None:
                    continue
                    
                # Extraire UPOS
                upos = token.get("upostag", token.get("upos", "_"))
                
                # Extraire confidence
                confidence = None
                misc = token.get("misc", {})
                if isinstance(misc, dict):
                    confidence_str = misc.get("Confidence")
                    if confidence_str:
                        try:
                            confidence = float(confidence_str)
                        except (ValueError, TypeError):
                            confidence = None
                
                conllu_data[speaker].append({
                    "form": token["form"],
                    "upos": upos,
                    "confidence": confidence
                })
    
    print(f"Données CONLLU chargées: {[f'{spk}: {len(toks)} tokens' for spk, toks in conllu_data.items()]}")
    
    # Traiter chaque tier de mots
    for tier in eaf.tiers():
        if not tier.ID.startswith("words@SPEAKER_"):
            continue
            
        match = re.match(r"words@SPEAKER_(\d+)", tier.ID)
        if not match:
            continue
            
        speaker = match.group(1)
        print(f"Traitement du speaker: {speaker}")
        
        # Vérifier si on a des données CONLLU pour ce speaker
        if speaker not in conllu_data:
            print(f"  Aucune donnée CONLLU pour le speaker {speaker}")
            continue
            
        conllu_tokens = conllu_data[speaker]
        eaf_annotations = list(tier)
        
        print(f"  Annotations EAF: {len(eaf_annotations)}, tokens CONLLU: {len(conllu_tokens)}")
        
        # Vérifier la correspondance des longueurs
        if len(eaf_annotations) != len(conllu_tokens):
            print(f"  ATTENTION: Nombre d'annotations EAF ({len(eaf_annotations)}) différent du nombre de tokens CONLLU ({len(conllu_tokens)})")
            # On continue avec le minimum
            min_length = min(len(eaf_annotations), len(conllu_tokens))
        else:
            min_length = len(eaf_annotations)
        
        # Créer les tiers UPOS et Confidence
        upos_tier_id = f"UPOS@SPEAKER_{speaker}"
        confidence_tier_id = f"UPOS_confidence@SPEAKER_{speaker}"
        
        # Supprimer les tiers existants s'ils existent
        for existing_tier in eaf.tiers():
            if existing_tier.ID == upos_tier_id:
                eaf.remove_tier(existing_tier)
                break
                
        for existing_tier in eaf.tiers():
            if existing_tier.ID == confidence_tier_id:
                eaf.remove_tier(existing_tier)
                break
        
        # Créer les nouveaux tiers
        upos_tier = eaf.new_tier(upos_tier_id, upos_ling_type, parent_id=tier.ID)
        # confidence_tier = eaf.new_tier(confidence_tier_id, confidence_ling_type, parent_id=tier.ID)
        
        # Ajouter les annotations
        upos_count = 0
        confidence_count = 0
        
        for i in range(min_length):
            eaf_ann = eaf_annotations[i]
            conllu_token = conllu_tokens[i]
            
            # Vérifier la correspondance des formes
            if eaf_ann.value != conllu_token["form"]:
                print(f"  Incohérence à la position {i}: EAF='{eaf_ann.value}' vs CONLLU='{conllu_token['form']}'")
                # On continue quand même
            
            # Annotation UPOS
            upos_value = conllu_token["upos"]
            try:
                if eaf_ann.from_ts and eaf_ann.to_ts:
                    upos_tier.new_annotation(
                        upos_value,
                        int(eaf_ann.from_ts.value),
                        int(eaf_ann.to_ts.value),
                        ann_ref_id=eaf_ann.ID
                    )
                else:
                    upos_tier.new_annotation(upos_value, ann_ref_id=eaf_ann.ID)
                upos_count += 1
            except Exception as e:
                print(f"  Erreur création UPOS '{upos_value}': {e}")
            
            # Annotation Confidence
            if conllu_token["confidence"] is not None:
                confidence_value = f"{conllu_token['confidence']:.4f}"
                try:
                    # confidence_tier.new_annotation(confidence_value, ann_ref_id=eaf_ann.ID)
                    confidence_count += 1
                except Exception as e:
                    print(f"  Erreur création Confidence '{confidence_value}': {e}")
        
        print(f"  UPOS créés: {upos_count}, Confidence créés: {confidence_count}")
    
    tier = eaf['default']

    # Remove annotations of that tier from the global map
    for ann in tier.annotations:
        eaf._Doc__ann_map.pop(ann.ID, None)

    # Remove tier node from XML
    eaf._Doc__xml_root.remove(tier._Tier__xml_node)

    # Remove from Doc.__tiers and rebuild tier_map
    eaf._Doc__tiers.remove(tier)
    eaf._reset_tier_map()

    # Sauvegarder
    eaf.save(output_eaf)
    print(f"Fichier EAF sauvegardé: {output_eaf}")
    
    # Ajouter le vocabulaire contrôlé
    add_controlled_vocabulary_directly(output_eaf, cv_id, upos_vocabulary)

def eaf_to_conllu(eaf_path, output_conllu, sentence_segmentation=True):
    """
    Convertit un fichier EAF en fichier CONLLU.
    Extrait les mots des tiers et les exporte en format CONLLU.
    Si des tiers UPOS et UPOS_confidence existent, ils sont utilisés.
    """
    eaf_path_trmt = Path(eaf_path)
    filename = str(eaf_path_trmt.stem)
    
    # Charger le fichier EAF
    eaf = elan.read_eaf(eaf_path)
    
    # Récupérer tous les tiers
    all_tiers = {tier.ID: tier for tier in eaf.tiers()}
    
    # Récupérer tous les tiers de mots
    word_tiers = [tier for tier_id, tier in all_tiers.items() 
                  if tier_id.startswith("words@SPEAKER_")]
    
    if not word_tiers:
        print("Aucun tier 'words@SPEAKER_' trouvé dans le fichier EAF.")
        return
    
    # Préparer les données pour chaque locuteur
    speaker_data = {}
    
    for tier in word_tiers:
        # Extraire le code du locuteur
        match = re.match(r"words@SPEAKER_(\d+)", tier.ID)
        if not match:
            continue
            
        speaker_id = match.group(1)
        
        # Vérifier l'existence des tiers UPOS et UPOS_confidence pour ce locuteur
        upos_tier_id = f"UPOS@SPEAKER_{speaker_id}"
        confidence_tier_id = f"UPOS_confidence@SPEAKER_{speaker_id}"
        
        upos_tier = all_tiers.get(upos_tier_id)
        confidence_tier = all_tiers.get(confidence_tier_id)
        
        # Collecter toutes les annotations du tier words
        word_annotations = []
        for annotation in tier:
            if annotation.value and annotation.value.strip():
                word_annotations.append({
                    'form': annotation.value.strip(),
                    'start': int(annotation.from_ts.value) if annotation.from_ts else 0,
                    'end': int(annotation.to_ts.value) if annotation.to_ts else 0,
                    'id': annotation.ID
                })
        
        # Trier par temps de début
        word_annotations.sort(key=lambda x: x['start'])
        
        # Récupérer les UPOS et scores de confiance correspondants
        for word_ann in word_annotations:
            # Initialiser avec des valeurs par défaut
            word_ann['upos'] = "_"
            word_ann['confidence'] = None
            
            # Chercher l'annotation UPOS correspondante (par référence)
            if upos_tier:
                # Recherche par ann_ref_id (l'ID de l'annotation word)
                for upos_ann in upos_tier:
                    if upos_ann.ann_ref_id == word_ann['id']:
                        word_ann['upos'] = upos_ann.value if upos_ann.value else "_"
                        break
                
                # Fallback: recherche par chevauchement temporel si ann_ref_id non trouvé
                if word_ann['upos'] == "_":
                    for upos_ann in upos_tier:
                        if (upos_ann.from_ts and upos_ann.to_ts and
                            word_ann['start'] == int(upos_ann.from_ts.value) and
                            word_ann['end'] == int(upos_ann.to_ts.value)):
                            word_ann['upos'] = upos_ann.value if upos_ann.value else "_"
                            break
            
            # Chercher le score de confiance correspondant
            if confidence_tier:
                for conf_ann in confidence_tier:
                    if conf_ann.ann_ref_id == word_ann['id']:
                        try:
                            word_ann['confidence'] = float(conf_ann.value)
                        except (ValueError, TypeError):
                            word_ann['confidence'] = None
                        break
                
                # Fallback: recherche par chevauchement temporel
                if word_ann['confidence'] is None:
                    for conf_ann in confidence_tier:
                        if (conf_ann.from_ts and conf_ann.to_ts and
                            word_ann['start'] == int(conf_ann.from_ts.value) and
                            word_ann['end'] == int(conf_ann.to_ts.value)):
                            try:
                                word_ann['confidence'] = float(conf_ann.value)
                            except (ValueError, TypeError):
                                word_ann['confidence'] = None
                            break
        
        speaker_data[speaker_id] = {
            'tier_id': tier.ID,
            'annotations': word_annotations,
            'speaker_exact': speaker_id,
            'has_upos': upos_tier is not None,
            'has_confidence': confidence_tier is not None
        }
    
    # Générer le CONLLU avec la bibliothèque conllu
    tokenlists = []
    sentence_id = 1
    
    for speaker_id, data in speaker_data.items():
        annotations = data['annotations']
        
        if not annotations:
            continue
            
        if sentence_segmentation:
            # Segmenter en phrases basées sur les pauses temporelles
            sentences = segment_into_sentences(annotations)
        else:
            # Une seule phrase par locuteur
            sentences = [annotations]
        
        for sent_idx, sentence_annotations in enumerate(sentences, 1):
            if not sentence_annotations:
                continue
                
            # Créer les métadonnées de la phrase
            sent_id = f"{filename}_spk{speaker_id}_{sentence_id}"
            start_time = sentence_annotations[0]['start']
            end_time = sentence_annotations[-1]['end']
            text = ' '.join(ann['form'] for ann in sentence_annotations)
            
            metadata = {
                'sent_id': sent_id,
                'speaker': data['speaker_exact'],
                'text': text,
                'TimeStart': str(start_time),
                'TimeEnd': str(end_time)
            }
            
            # Créer les tokens pour cette phrase
            tokens = []
            for token_idx, ann in enumerate(sentence_annotations, 1):
                # Préparer le champ MISC - doit être un dictionnaire ou None
                misc_dict = {}
                
                # Ajouter les informations temporelles
                misc_dict['TimeStart'] = str(ann['start'])
                misc_dict['TimeEnd'] = str(ann['end'])
                
                # Ajouter le score de confiance si disponible
                if ann['confidence'] is not None:
                    # Formater à 4 décimales comme dans inject_upos_tier_into_eaf
                    misc_dict['Confidence'] = f"{ann['confidence']:.4f}"
                
                # Créer le dictionnaire du token
                token_dict = {
                    'id': token_idx,
                    'form': ann['form'],
                    'lemma': '_',
                    'upostag': ann['upos'],  # Utiliser l'UPOS récupéré ou "_"
                    'xpostag': '_',
                    'feats': '_',
                    'head': '_',
                    'deprel': '_',
                    'deps': '_',
                    'misc': misc_dict if misc_dict else '_'
                }
                
                tokens.append(token_dict)
            
            # Créer l'objet TokenList
            tokenlist = TokenList(tokens, metadata)
            tokenlists.append(tokenlist)
            sentence_id += 1
    
    # Écrire le fichier CONLLU
    with open(output_conllu, 'w', encoding='utf-8') as fout:
        for tokenlist in tokenlists:
            fout.write(tokenlist.serialize())
    
    print(f"Fichier CONLLU généré : {output_conllu}")
    print(f"Nombre de phrases : {len(tokenlists)}")
    
    # Afficher un résumé des données UPOS trouvées
    upos_count = sum(1 for data in speaker_data.values() for ann in data['annotations'] 
                     if ann.get('upos', '_') != '_')
    conf_count = sum(1 for data in speaker_data.values() for ann in data['annotations'] 
                     if ann.get('confidence') is not None)
    
    print(f"UPOS trouvés : {upos_count}/{sum(len(data['annotations']) for data in speaker_data.values())}")
    print(f"Scores de confiance trouvés : {conf_count}/{sum(len(data['annotations']) for data in speaker_data.values())}")

def segment_into_sentences(annotations, pause_threshold=1000):
    """
    Segmente les annotations en phrases basées sur les pauses temporelles.
    
    Args:
        annotations: Liste d'annotations triées par temps
        pause_threshold: Seuil de pause en ms pour segmenter les phrases
    
    Returns:
        Liste de listes d'annotations (chaque sous-liste est une phrase)
    """
    if not annotations:
        return []
    
    sentences = []
    current_sentence = [annotations[0]]
    
    for i in range(1, len(annotations)):
        current_ann = annotations[i]
        prev_ann = annotations[i-1]
        
        # Vérifier la pause entre la fin du token précédent et le début du courant
        pause_duration = current_ann['start'] - prev_ann['end']
        
        if pause_duration > pause_threshold:
            # Nouvelle phrase
            if current_sentence:
                sentences.append(current_sentence)
            current_sentence = [current_ann]
        else:
            current_sentence.append(current_ann)
    
    # Ajouter la dernière phrase
    if current_sentence:
        sentences.append(current_sentence)
    
    return sentences

def main():
    """Fonction principale avec interface en ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Conversion entre fichiers EAF (ELAN) et CONLLU",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        Exemples d'utilisation:
        
        # Synchronisation CONLLU -> EAF (injection des POS)
        python eaf_conllu_tools.py sync --eaf input.eaf --conllu input.conllu --output output.eaf
        
        # Conversion EAF -> CONLLU (sans POS)
        python eaf_conllu_tools.py convert --eaf input.eaf --output output.conllu
        
        # Avec tolérance temporelle pour la synchronisation
        python eaf_conllu_tools.py sync --eaf input.eaf --conllu input.conllu --output output.eaf --tolerance 5
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commande à exécuter')
    
    # Parser pour la synchronisation
    sync_parser = subparsers.add_parser('sync', help='Synchroniser les POS du CONLLU vers l\'EAF')
    sync_parser.add_argument('--eaf', required=True, help='Fichier EAF d\'entrée')
    sync_parser.add_argument('--conllu', required=True, help='Fichier CONLLU d\'entrée')
    sync_parser.add_argument('--output', required=True, help='Fichier EAF de sortie')
    sync_parser.add_argument('--tolerance', type=int, default=2, 
                           help='Tolérance temporelle en ms (défaut: 2)')
    
    # Parser pour la conversion
    convert_parser = subparsers.add_parser('convert', help='Convertir EAF vers CONLLU sans synchronisation')
    convert_parser.add_argument('--eaf', required=True, help='Fichier EAF d\'entrée')
    convert_parser.add_argument('--output', required=True, help='Fichier CONLLU de sortie')
    convert_parser.add_argument('--no-segmentation', action='store_true',
                              help='Désactiver la segmentation en phrases')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        if args.command == 'sync':
            print(f"Synchronisation EAF -> CONLLU")
            print(f"  EAF input: {args.eaf}")
            print(f"  CONLLU input: {args.conllu}")
            print(f"  EAF output: {args.output}")
            print(f"  Tolérance: {args.tolerance}ms")
            print("-" * 50)
            
            inject_upos_tier_into_eaf(args.eaf, args.conllu, args.output, args.tolerance)
            
        elif args.command == 'convert':
            print(f"Conversion EAF -> CONLLU")
            print(f"  EAF input: {args.eaf}")
            print(f"  CONLLU output: {args.output}")
            print(f"  Segmentation: {'Non' if args.no_segmentation else 'Oui'}")
            print("-" * 50)
            
            eaf_to_conllu(args.eaf, args.output, not args.no_segmentation)
            
    except FileNotFoundError as e:
        print(f"Erreur: Fichier non trouvé - {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Erreur lors de l'exécution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()