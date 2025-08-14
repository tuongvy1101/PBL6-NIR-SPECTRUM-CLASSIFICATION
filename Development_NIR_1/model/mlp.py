import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size=[128, 64, 32], output_size=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size[0]),
            nn.ReLU(),
            nn.Linear(hidden_size[0], hidden_size[1]),
            nn.ReLU(),
            nn.Linear(hidden_size[1], hidden_size[2]),
            nn.ReLU(),
            nn.Linear(hidden_size[2], output_size)
        )
    def forward(self, x):
        return self.layers(x)