import torch
import torch.nn as nn

class Classifer(nn.Module):
    def __init__(self, embedding_dim=128, num_classes=4):
        super(Classifer, self).__init__()
        self.num_classes = num_classes
        self.classifier_head = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    def forward (self, x):
        return self.classifier_head(x)
    
    