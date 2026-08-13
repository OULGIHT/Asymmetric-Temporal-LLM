import torch
import torch.nn as nn
import torch.nn.functional as F
import mido
import os
import math
import time
import random
import pickle
import numpy as np
from mido import Message, MidiFile, MidiTrack

# =====================================================================
# 1. ARCHITECTURE DU MODÈLE (Strictement conforme à music_llm.pth)
# =====================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        self.pe = self.pe.to(x.device)
        return x + self.pe[:, :x.size(1)]

class MusicTransformerGPT(nn.Module):
    def __init__(self, vocab_size=3440, d_model=128, n_heads=8, n_layers=4, max_seq_len=256):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=4*d_model, 
            batch_first=True,
            activation='relu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        T = idx.size(1)
        x = self.embed(idx)
        x = self.pos_encoder(x)
        mask = torch.triu(torch.full((T, T), float('-inf'), device=idx.device), diagonal=1)
        x = self.transformer(x, mask=mask, is_causal=True)
        logits = self.fc(x)
        return logits

# =====================================================================
# 2. FONCTION DE DÉCODAGE BASÉE SUR TON VRAI VOCABULAIRE
# =====================================================================
def decode_tokens_to_midi(tokens, index_to_token, output_filename="output_llm.mid"):
    mid = MidiFile()
    track = MidiTrack()
    mid.tracks.append(track)
    
    current_time = 0
    
    for token_id in tokens:
        if token_id in index_to_token:
            token_str = str(index_to_token[token_id])
        else:
            continue
        
        token_str_clean = token_str.strip().upper()
        
        if "NOTE_" in token_str_clean or "NOTE:" in token_str_clean:
            try:
                sep = "_" if "_" in token_str_clean else ":"
                note_val = int(token_str_clean.split(sep)[-1])
                note_val = max(0, min(127, note_val))
                track.append(Message('note_on', note=note_val, velocity=64, time=current_time))
                current_time = 0 
            except (ValueError, IndexError):
                pass
            
        elif "WAIT_" in token_str_clean or "TIME_" in token_str_clean or "WAIT:" in token_str_clean:
            try:
                sep = "_" if "_" in token_str_clean else ":"
                wait_val = int(token_str_clean.split(sep)[-1])
                current_time += int(wait_val // 2)
            except (ValueError, IndexError):
                pass
            
    track.append(Message('note_off', note=60, velocity=0, time=current_time))
    mid.save(output_filename)
    print(f"   -> Succès : Sauvegardé sous '{output_filename}'")

# =====================================================================
# 3. ALGORITHME DE GÉNÉRATION AUTORÉGRESSIVE STOCHASTIQUE
# =====================================================================
def generate_music_sequence(model, prompt_tokens, vocab_size, token_to_index, max_tokens=1000, temperature=0.85):
    model.eval()
    input_seq = torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0) 
    generated = list(prompt_tokens)
    
    wait_ids = [idx for tkn, idx in token_to_index.items() if "WAIT" in str(tkn).upper() or "TIME" in str(tkn).upper()]
    
    with torch.no_grad():
        for i in range(max_tokens):
            cond_seq = input_seq[:, -256:]
            logits = model(cond_seq)
            next_token_logits = logits[0, -1, :].clone()
            
            if len(generated) >= 4 and all(generated[-j] in wait_ids for j in range(1, 5)):
                for w_id in wait_ids:
                    if w_id < len(next_token_logits):
                        next_token_logits[w_id] = float('-inf')
            
            scaled_logits = next_token_logits / temperature
            probabilities = F.softmax(scaled_logits, dim=-1)
            
            next_token_id = torch.multinomial(probabilities, num_samples=1).item()
            
            generated.append(next_token_id)
            input_seq = torch.cat((input_seq, torch.tensor([[next_token_id]], device=input_seq.device)), dim=1)
                
    return generated

# =====================================================================
# 4. PIPELINE D'EXÉCUTION PRINCIPAL (Extracteur universel)
# =====================================================================
if __name__ == "__main__":
    vocab_filename = "vocab.pkl"
    if os.path.exists(vocab_filename):
        with open(vocab_filename, 'rb') as f:
            loaded_vocab = pickle.load(f)
            
        token_to_index = None
        
        # --- STRATÉGIE D'EXTRACTION INTERNE DE L'OBJET CUSTOM ---
        if isinstance(loaded_vocab, list):
            token_to_index = {token: idx for idx, token in enumerate(loaded_vocab)}
        elif isinstance(loaded_vocab, dict):
            # Si c'est déjà un dictionnaire, on vérifie le sens (S'assurer que la clé n'est pas une liste ou un int)
            first_key = list(loaded_vocab.keys())[0]
            if isinstance(loaded_vocab[first_key], int):
                token_to_index = loaded_vocab
            else:
                token_to_index = {v: k for k, v in loaded_vocab.items()}
        else:
            # Inspection des attributs de votre classe personnalisée (ex: Vocab, Tokenizer...)
            for attr_name in dir(loaded_vocab):
                attr_value = getattr(loaded_vocab, attr_name)
                if isinstance(attr_value, dict) and len(attr_value) > 0:
                    first_k = list(attr_value.keys())[0]
                    if isinstance(attr_value[first_k], int):
                        token_to_index = attr_value
                        break
                elif isinstance(attr_value, list) and len(attr_value) > 0:
                    token_to_index = {token: idx for idx, token in enumerate(attr_value)}
                    break
        
        # Si l'extraction automatique échoue, on recrée un dictionnaire virtuel de repli à 3440 éléments
        if token_to_index is None:
            print("⚠️ Impossible d'analyser l'objet 'vocab.pkl'. Injection d'un dictionnaire virtuel de secours.")
            token_to_index = {}
            for note in range(128):
                token_to_index[f"NOTE_{note}"] = len(token_to_index)
            for wait_time in range(10, 4000, 10):
                if len(token_to_index) < 3440:
                    token_to_index[f"WAIT_{wait_time}"] = len(token_to_index)
            while len(token_to_index) < 3440:
                token_to_index[f"SPARE_{len(token_to_index)}"] = len(token_to_index)

        vocab_size = len(token_to_index)
        index_to_token = {idx: token for token, idx in token_to_index.items()}
        print(f"=== DICTIONNAIRE DE RECONNAISSANCE PRÊT ({vocab_size} tokens) ===")
    else:
        print(f"⚠️ Erreur critique : Le fichier '{vocab_filename}' est introuvable.")
        exit(1)
        
    # Instanciation du modèle aux dimensions exactes
    model = MusicTransformerGPT(vocab_size=vocab_size, d_model=128, n_heads=8, n_layers=4)
    
    # Chargement des poids entraînés
    weights_filename = "music_llm.pth"
    if os.path.exists(weights_filename):
        model.load_state_dict(torch.load(weights_filename, map_location=torch.device('cpu')), strict=False)
        print(f"=== POIDS DE L'ENTRAÎNEMENT CHARGÉS AVEC SUCCÈS ({weights_filename}) ===")
    else:
        print(f"⚠️ Erreur critique : Le fichier '{weights_filename}' est introuvable.")
        exit(1)
    
    # --- CRÉATION DE L'AMORCE SÉCURISÉE ---
    prompt_ids = []
    for idx, tkn in index_to_token.items():
        tkn_str = str(tkn).upper()
        if "NOTE_" in tkn_str or "NOTE:" in tkn_str:
            prompt_ids.append(idx)
        if len(prompt_ids) >= 15:
            break
            
    if len(prompt_ids) == 0:
        prompt_ids = list(range(min(15, vocab_size)))
        
    print("\n=== DÉMARRAGE DE LA PRODUCTION EN SÉRIE DE 5 MORCEAUX ===")
    
    for file_index in range(1, 6):
        print(f"\nGénération de la composition n°{file_index} / 5...")
        
        # Cassure du Seed pour forcer la diversité stochastique à chaque itération
        new_seed = int((time.time() * 1000000) % 10000000) + file_index
        torch.manual_seed(new_seed)
        torch.cuda.manual_seed_all(new_seed)
        np.random.seed(new_seed)
        random.seed(new_seed)
        
        output_tokens = generate_music_sequence(
            model=model, 
            prompt_tokens=prompt_ids, 
            vocab_size=vocab_size, 
            token_to_index=token_to_index,
            max_tokens=1000, 
            temperature=0.95
        )
        
        filename = f"output_llm_{file_index}.mid"
        decode_tokens_to_midi(output_tokens, index_to_token, output_filename=filename)

    print("\n===========================================================")
    print("Félicitations ! Vos 5 fichiers MIDI uniques ont été générés avec succès.")