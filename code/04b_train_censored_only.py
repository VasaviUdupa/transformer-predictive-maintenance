"""
Quick script to train only the Censored LSTM (the missing 3rd model)
"""
import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import set_seed, get_device, CensoredMSELoss

set_seed(42)
device = get_device()
DATA_DIR = '../data'
RESULTS_DIR = '../results'

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

class TransformerDataset(Dataset):
    def __init__(self, sequences, labels, censored_mask):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.FloatTensor(labels)
        self.censored_mask = torch.BoolTensor(censored_mask)
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx], self.censored_mask[idx]

class LSTM_RUL(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super(LSTM_RUL, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        out = self.dropout(h_n[-1])
        return self.fc(out).squeeze(1)

print("Training CENSORED LSTM only...")
train_data = np.load(f'{DATA_DIR}/processed_train.npz', allow_pickle=True)
test_data = np.load(f'{DATA_DIR}/processed_test.npz', allow_pickle=True)

train_dataset = TransformerDataset(train_data['sequences_scaled'],
                                   train_data['rul_labels'],
                                   train_data['censored_mask'])
test_dataset = TransformerDataset(test_data['sequences_scaled'],
                                 test_data['rul_labels'],
                                 test_data['censored_mask'])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = LSTM_RUL(input_size=4).to(device)
criterion = CensoredMSELoss(threshold=1093)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print(f"Training for {EPOCHS} epochs...")
for epoch in range(EPOCHS):
    model.train()
    for sequences, labels, censored_mask in train_loader:
        sequences = sequences.to(device)
        labels = labels.to(device)
        censored_mask = censored_mask.to(device)
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, labels, censored_mask)
        loss.backward()
        optimizer.step()
    if (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch+1}/{EPOCHS}")

torch.save(model.state_dict(), f'{RESULTS_DIR}/rul_censored_lstm.pth')
print(f"✓ Saved: {RESULTS_DIR}/rul_censored_lstm.pth")
