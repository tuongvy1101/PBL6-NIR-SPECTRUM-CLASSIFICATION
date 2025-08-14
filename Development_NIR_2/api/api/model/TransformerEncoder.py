import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SelfAttention(nn.Module):
    def __init__(self, embedding_dim=128, key_dim=64):
        super(SelfAttention, self).__init__()
        self.embedding_dim = embedding_dim
        self.key_dim = key_dim

        self.W = nn.Parameter(torch.randn(embedding_dim, 3*key_dim))
    
    def forward(self, x):
        qkv = torch.matmul(x, self.W)
        
        q = qkv[:, :, :self.key_dim]
        k = qkv[:, :, self.key_dim:self.key_dim*2]
        v = qkv[:, :, self.key_dim*2:]

        k_T = torch.transpose(k, -2, -1)
        dot_product = torch.matmul(q, k_T)

        scaled_dot_product = dot_product / np.sqrt(self.key_dim)

        attention = F.softmax(scaled_dot_product, dim=1)
        output = torch.matmul(attention, v)
        return output
    
class MultiHealdSelfAttention(nn.Module):
    def __init__(self, embedding_dim=128, num_heads=12):
        super(MultiHealdSelfAttention, self).__init__()
        self.num_heads = num_heads
        self.embedding_dim = embedding_dim

        assert embedding_dim % num_heads == 0
        self.key_dim = embedding_dim // num_heads

        self.attention_list = [SelfAttention(embedding_dim, self.key_dim) for _ in range(num_heads)]
        self.multi_head_attention = nn.ModuleList(self.attention_list)

        self.W = nn.Parameter(torch.randn(num_heads * self.key_dim, embedding_dim))
    
    def forward(self, x):
        attention_scores = [attention(x) for attention in self.multi_head_attention]
        Z = torch.cat(attention_scores, -1)
        attention_score = torch.matmul(Z, self.W)
        return attention_score

class MultiLayerPerceptron(nn.Module):
    def __init__(self, embedding_dim=128, hidden_dim=256):
        super(MultiLayerPerceptron, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

    def forward(self, x):
        return self.mlp(x)

class DualMultiLayerPerceptron(nn.Module):
    def __init__(self, embedding_dim=128, hidden_dim=256):
        super(DualMultiLayerPerceptron, self).__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.branch_1 = nn.Sequential(
            nn.Linear(int(embedding_dim/2), int(hidden_dim/2)),
            nn.GELU(),
            nn.Linear(int(hidden_dim/2), int(embedding_dim/2))
        )
        self.branch_2 = nn.Sequential(
            nn.Linear(int(embedding_dim/2), int(hidden_dim/2)),
            nn.GELU(),
            nn.Linear(int(hidden_dim/2), int(embedding_dim/2))
        )
    def forward(self, x):
        x1, x2 = torch.split(x, int(self.embedding_dim/2), dim=-1)
        y1 = self.branch_1(x1)
        y2 = self.branch_2(x2)
        return torch.cat((y1, y2), dim=-1)

class TransformerEncoder(nn.Module):
    def __init__(self, embedding_dim=128, num_heads=12, hidden_dim=256, dropout=0.1, type_mlp='Dual'):
        super(TransformerEncoder, self).__init__()
        self.MHSA = MultiHealdSelfAttention(embedding_dim, num_heads)

        if type_mlp == 'Normal':
            self.MLP = MultiLayerPerceptron(embedding_dim, hidden_dim)
        elif type_mlp == 'Dual':
            self.MLP = DualMultiLayerPerceptron(embedding_dim, hidden_dim)

        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(self, x):
        out_1 =  self.dropout1(x)
        out_2 = self.layer_norm1(out_1)
        mhsa_out = self.MHSA(out_2)
        out_3 = self.dropout3(mhsa_out)
        res_out = x + out_3
        out_4 = self.layer_norm2(res_out)
        mlp_out = self.MLP(out_4)
        out_5 = self.dropout3(mlp_out)
        output = res_out + out_5
        return output


    
