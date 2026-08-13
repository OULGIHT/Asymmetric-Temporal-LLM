import os
import glob
import pickle
import miditoolkit

# --- CONFIGURATION ---
MIDI_INPUT_PATH = "midi_files/*.mid"  # Dossier contenant tes fichiers MIDI
OUTPUT_PATH = "data_tokens/"          # Dossier où seront sauvés les .pkl
MAX_FILES = 500                       # Limite à 500 fichiers pour ton Master

def midi_to_tokens(midi_path):
    """Convertit un fichier MIDI en une liste de tokens (Type, Valeur)."""
    try:
        midi_obj = miditoolkit.midi.parser.MidiFile(midi_path)
        # On ne garde que les notes du premier instrument (souvent le piano)
        notes = midi_obj.instruments[0].notes
        notes.sort(key=lambda x: x.start)

        tokens = []
        last_start = 0

        for note in notes:
            # Calcul du décalage temporel (Wait)
            wait_time = note.start - last_start
            if wait_time > 0:
                tokens.append(("WAIT", wait_time))
            
            # Information de la note
            tokens.append(("NOTE", note.pitch))
            last_start = note.start
        
        return tokens
    except Exception as e:
        print(f"Erreur sur {midi_path}: {e}")
        return None

def run_preprocessing():
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)

    files = glob.glob(MIDI_INPUT_PATH)[:MAX_FILES]
    print(f"Traitement de {len(files)} fichiers MIDI...")

    for i, file_path in enumerate(files):
        tokens = midi_to_tokens(file_path)
        if tokens:
            file_name = os.path.basename(file_path).replace(".mid", ".pkl")
            with open(os.path.join(OUTPUT_PATH, file_name), "wb") as f:
                pickle.dump(tokens, f)
        
        if (i + 1) % 50 == 0:
            print(f"Avancement : {i + 1}/{len(files)}")

    print(f"Prétraitement terminé. Les fichiers sont dans {OUTPUT_PATH}")

if __name__ == "__main__":
    run_preprocessing()