import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0)) # Bonne pratique d'ingénierie : pas d'envoi manuel sur le device

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class MusicTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=8, num_layers=4, max_seq_len=256):
        super(MusicTransformer, self).__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=512, 
            batch_first=True, 
            dropout=0.1,
            activation='relu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x, return_last_only=False):
        T = x.size(1)
        x = self.embed(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        
        # Masque causal indispensable pour la génération autorégressive de musique
        mask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), diagonal=1)
        x = self.transformer(x, mask=mask, is_causal=True)
        
        logits = self.fc(x)
        
        # Permet de basculer entre le mode entraînement rapide (dernier token) et génération (séquence complète)
        if return_last_only:
            return logits[:, -1, :]
        return logits
