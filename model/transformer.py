import torch
import torch.nn as nn
import torch.nn.functional as F
from model.utils import MultiHeadedAttention
from model.patch_embedding import PatchEmbedding


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.emb_dim = config['emb_dim']
        self.mha = MultiHeadedAttention(config)
        ff_hidden_dim = config['ff_hidden_dim']
        ff_dropout = config.get('ff_dropout', 0.0)
        self.attn_layernorm = nn.LayerNorm(self.emb_dim)
        self.ff_layernorm = nn.LayerNorm(self.emb_dim)
        self.ff = nn.Sequential(
            nn.Linear(self.emb_dim, ff_hidden_dim),
            nn.GELU(),
            nn.Dropout(ff_dropout),
            nn.Linear(ff_hidden_dim, self.emb_dim),
            nn.Dropout(ff_dropout)
        )
        
    def forward(self, x):
        #Multi-headed self-attention
        attn_out = self.mha(self.attn_layernorm(x))
        x = x + attn_out
        
        #Feed-forward network
        ff_out = self.ff(self.ff_layernorm(x))
        x = x + ff_out
        
        return x


class ViT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embedding = PatchEmbedding(config)
        n_transformer_blocks = config['n_transformer_blocks']
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(n_transformer_blocks)
        ])
        self.emb_dim = config['emb_dim']
        n_classes = config['n_classes']
        self.norm = nn.LayerNorm(self.emb_dim)
        self.fc_layer = nn.Linear(self.emb_dim, n_classes)
        
    def forward(self, x):
        x = self.patch_embedding(x)
        
        for block in self.transformer_blocks:
            x = block(x)
        
        x = self.norm(x)
        
        class_token_final = x[:, 0]
        out = self.fc_layer(class_token_final)
        
        return out