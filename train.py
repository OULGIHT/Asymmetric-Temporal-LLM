import torch
import torch.nn as nn
import pickle
import glob
from model import MusicTransformer
from plot_utils import generate_training_plot

DATA_PATH = "data_tokens/*.pkl"
SEQ_LEN, EPOCHS, BATCH_SIZE, LR, MAX_SEQ = 100, 50, 64, 0.0005, 20000

def train():
    all_tokens = []
    for pkl_file in glob.glob(DATA_PATH):
        with open(pkl_file, 'rb') as f:
            for item in pickle.load(f): all_tokens.append(tuple(item))

    vocab = sorted(list(set(all_tokens)))
    char_to_int = {c: i for i, c in enumerate(vocab)}
    
    inputs, targets = [], []
    for i in range(min(len(all_tokens) - SEQ_LEN, MAX_SEQ)):
        inputs.append([char_to_int[all_tokens[i+j]] for j in range(SEQ_LEN)])
        targets.append(char_to_int[all_tokens[i+SEQ_LEN]])

    X, Y = torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)
    model = MusicTransformer(len(vocab))
    optimizer, criterion = torch.optim.Adam(model.parameters(), lr=LR), nn.CrossEntropyLoss()
    h_loss, h_acc = [], []

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(X.size(0))
        e_loss, corr, total = 0, 0, 0
        for i in range(0, X.size(0), BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            optimizer.zero_grad()
            out = model(X[idx])
            loss = criterion(out, Y[idx])
            loss.backward()
            optimizer.step()
            e_loss += loss.item()
            corr += (torch.max(out, 1)[1] == Y[idx]).sum().item()
            total += Y[idx].size(0)
        
        h_loss.append(e_loss/(X.size(0)/BATCH_SIZE))
        h_acc.append((corr/total)*100)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {h_loss[-1]:.4f} | Acc: {h_acc[-1]:.2f}%")

    torch.save(model.state_dict(), "music_llm.pth")
    with open("vocab.pkl", "wb") as f: pickle.dump((vocab, char_to_int), f)
    generate_training_plot(h_loss, h_acc, "courbe_llm.png")

if __name__ == "__main__": train()