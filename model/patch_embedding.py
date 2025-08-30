import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

class PatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        image_height = config['image_height']
        image_width = config['image_width']
        im_channels = config['in_channels']
        
        self.patch_height = config['patch_height']
        self.patch_width = config['patch_width']
        patch_emb_dropout = config.get('patch_emb_dropout', 0.0)
        n_patches = (image_height // self.patch_height) * (image_width // self.patch_width)
        
        self.patch_dim = im_channels * self.patch_height * self.patch_width
        self.emb_dim = config['emb_dim']
        
        self.patch_embedder = nn.Sequential(
            nn.Linear(self.patch_dim, self.emb_dim)
        )
        
        #create positional encodings
        self.positional_encodings = nn.Parameter(torch.randn(1, n_patches+1, self.emb_dim))
        
        #class token
        self.class_token = nn.Parameter(torch.randn(self.emb_dim))
        
        #Dropout layer
        self.pe_dropout = nn.Dropout(patch_emb_dropout)
        
    def forward(self, x):
        batch_size = x.shape[0]
        #x shape: (batch_size, in_channels, image_height, image_width)
        #transformation: (b, c, h, w) -> (b, n_patches, patch_dim)
        rearrange(
            x, 
            'b c (nh ph) (nw pw) -> b (nh nw) (ph pw c)', 
            ph=self.patch_height, pw=self.patch_width
        )
        
        out = self.patch_embedder(x)  # (b, n_patches, emb_dim)
        
        #prepend class token to the beginning of the sequence
        class_token = repeat(self.class_token, 'd -> b 1 d', b=batch_size)
        out = torch.cat((class_token, out), dim=1)
        
        #add positional encodings
        out += self.positional_encodings
        
        #apply dropout
        out = self.pe_dropout(out)
        
        return out
    
        

        
        