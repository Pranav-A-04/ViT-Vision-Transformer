import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

class MultiHeadedAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.emb_dim = config['emb_dim']
        self.n_heads = config['n_heads']
        self.head_dim = config['head_dim']
        self.drop_prob = config.get('attn_dropout', 0.0)
        self.attn_dim = self.n_heads * self.head_dim
        
        self.qkv_projection = nn.Linear(self.emb_dim, 3 * self.attn_dim, bias=False)
        self.out_projection = nn.Linear(self.attn_dim, self.emb_dim)
        self.attn_dropout = nn.Dropout(self.drop_prob)
    
    def forward(self, x):
        B, N = x.shape[:2]
        q,k,v = self.qkv_projection(x).split(self.attn_dim, dim=-1)
        
        # batch, n_patchs, (n_heads, head_dim) -> batch, n_heads, n_patches, head_dim
        q = rearrange(
            q, 'b n (nh h_dim) -> b nh n h_dim', nh=self.n_heads, h_dim=self.head_dim
        )
        
        k = rearrange(
            k, 'b n (nh h_dim) -> b nh n h_dim', nh=self.n_heads, h_dim=self.head_dim
        )
        
        v = rearrange(
            v, 'b n (nh h_dim) -> b nh n h_dim', nh=self.n_heads, h_dim=self.head_dim
        )
        
        attention = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention = F.softmax(attention, dim=-1)
        attention = self.attn_dropout(attention)
        
        out = torch.matmul(attention, v)  # (b, nh, n_patches, head_dim)
        
        out = rearrange(
            out, 'b nh n h_dim -> b n (nh h_dim)'
        )  # (b, n_patches, attn_dim)
        out = self.out_projection(out)  # (b, n_patches, emb_dim)
        
        return out
        
        