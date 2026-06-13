import torch 
from torch import nn 
from torch.nn import function as F 

import numpy as np 
from attention import self_attention 

class clip_embedding(nn.Module): 
    def __init__(self, n_vocab: int, n_embed: int, n_tokens: int): 
        super().__init__()
        self.token_embedding = nn.Embedding(n_vocab, n_embed)
        self.position_embedding = nn.Parameter(torch.zeros(n_tokens, n_embed))
    

    def forward(self, tokens): 
        x = self.token_embedding(tokens)
        x += self.position_embedding
        return x

class clip_layer(nn.Module): 
    def __init__(self, n_head: int, n_embed: int): 
        super().__init__()

        self.layernorm_1 = nn.LayerNorm(n_embed)
        self.attention = self_attention(n_head, n_embed)
        self.layernorm_2 = nn.LayerNorm(n_embed) 
        self.linear_1 = nn.Linear(n_embed, 4*n_embed)
        self.linear_2 = nn.Linear(4*embed, n_embed) 

    def forward(self, x:torch.Tensor) -> torch.Tensor: 
        residue = x 
        x = self.layernorm_1(x) 
        x = self.attention(x, causal_mask = True) 
        x += residue 

        residue = x 
        x = self.layernorm_2(x) 
        x = self.linear_1(X) 
        x = x* torch.sigmoid(1.702 *x) 
        x = self.linear_2(x) 
        x += residue 
        return x


class clip(nn.Module): 
    def __init__(self): 
        self.embedding = clip_embedding(49408, 768, 77)
        self.layers = nn.Module([
            clip_layer(12,768) for i in range(12)
        ])
        self.layernorm = nn.LayerNorm(768) 
        
    def forward(self, tokens: torch.LongTensor) -> torch.FloatTensor: 
        tokens = tokens.type(torch.long) 
        state = self.embedding(token)

        for layers in self.layers: 
            state = layer(state) 
        output = self.layernorm(state) 
        return output 