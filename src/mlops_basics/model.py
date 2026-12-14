# Архитектура = Linear -> LayerNorm -> SiLU -> Dropout (x2) -> Linear

import torch.nn as nn


class PressureMLP(nn.Module):
    def __init__(self, in_dim=4, hidden=(32, 16), dropout=0.1):
        super().__init__()
        # первый слой 
        self.fc1 = nn.Linear(in_dim, hidden[0])
        self.ln1 = nn.LayerNorm(hidden[0])
        self.act1 = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)

        # второй слой
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.ln2 = nn.LayerNorm(hidden[1])
        self.act2 = nn.SiLU()
        self.drop2 = nn.Dropout(dropout)

        # выход
        self.out = nn.Linear(hidden[1], 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.ln1(x)
        x = self.act1(x)
        x = self.drop1(x)

        x = self.fc2(x)
        x = self.ln2(x)
        x = self.act2(x)
        x = self.drop2(x)

        return self.out(x)