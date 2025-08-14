import torch
import torch.nn as nn
from model.MultiKernelBlock import MultiKernelBlock
from model.TransformerEncoder import TransformerEncoder
from model.Classifier import Classifer

class Model(nn.Module):
    def __init__(self, channel_size=32, patch_size=4, num_layers=12, embedding_dim=128, num_heads=12, hidden_dim=256, dropout=0.1, num_classes=4, type_mlp='Dual'):
        super(Model, self).__init__()
        self.patch_size = patch_size
        self.num_layers = num_layers
        self.channel_size = channel_size
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.num_classes = num_classes

        self.num_patches = int(512 / patch_size)
        self.W = nn.Parameter(torch.randn(patch_size * channel_size, embedding_dim))

        self.pos_embedding = nn.Parameter(torch.randn(self.num_patches + 1, embedding_dim))
        
        self.class_token = nn.Parameter(torch.rand(1, embedding_dim))

        transformer_encoder_list = [
            TransformerEncoder(embedding_dim, num_heads, hidden_dim, dropout, type_mlp=type_mlp) for _ in range(num_layers)
        ]

        self.mk_block = MultiKernelBlock(channel_size)

        self.transformer_encoder_layers = nn.Sequential(*transformer_encoder_list)

        self.classifier = Classifer(embedding_dim, num_classes)
    
    def forward(self, x):
        x = self.mk_block(x)
        patches = x.unfold(1, self.channel_size, self.channel_size).unfold(2, self.patch_size, self.patch_size)
        patches = patches.contiguous().view(patches.size(0), -1, self.channel_size * self.patch_size * 1).float()
        patch_embeddings = torch.matmul(patches, self.W)
        batch_size = patch_embeddings.shape[0]
        patch_embeddings = torch.cat((self.class_token.repeat(batch_size, 1 , 1), patch_embeddings), 1)
        patch_embeddings = patch_embeddings + self.pos_embedding
        transformer_encoder_output = self.transformer_encoder_layers(patch_embeddings)
        output_class_token = transformer_encoder_output[:, 0]
        y = self.classifier(output_class_token)
        return y