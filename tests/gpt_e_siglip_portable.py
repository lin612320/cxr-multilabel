"""Standalone SigLIP2 image encoder; architecture adapted from timm (Apache-2.0).
No text encoder, pretrained downloader, or external medical weights.
"""
import torch
from torch import nn
from torch.nn import functional as F
from gpt_e_dino_portable import Attention,Mlp

class PatchEmbed(nn.Module):
    def __init__(self): super().__init__(); self.proj=nn.Conv2d(3,768,16,16)
    def forward(self,x): return self.proj(x).flatten(2).transpose(1,2)

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.norm1=nn.LayerNorm(768,eps=1e-6); self.attn=Attention(); self.norm2=nn.LayerNorm(768,eps=1e-6); self.mlp=Mlp()
    def forward(self,x): x=x+self.attn(self.norm1(x)); return x+self.mlp(self.norm2(x))

class AttentionPool(nn.Module):
    def __init__(self):
        super().__init__(); self.latent=nn.Parameter(torch.zeros(1,1,768)); self.q=nn.Linear(768,768); self.kv=nn.Linear(768,1536); self.proj=nn.Linear(768,768); self.norm=nn.LayerNorm(768,eps=1e-6); self.mlp=Mlp()
    def forward(self,x):
        b,n,c=x.shape; q=self.q(self.latent.expand(b,-1,-1)).reshape(b,1,12,64).transpose(1,2); k,v=self.kv(x).reshape(b,n,2,12,64).permute(2,0,3,1,4).unbind(0); x=F.scaled_dot_product_attention(q,k,v,dropout_p=0.).transpose(1,2).reshape(b,1,c); x=self.proj(x); x=x+self.mlp(self.norm(x)); return x[:,0]

class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.pos_embed=nn.Parameter(torch.zeros(1,400,768)); self.patch_embed=PatchEmbed(); self.blocks=nn.Sequential(*[Block() for _ in range(12)]); self.norm=nn.LayerNorm(768,eps=1e-6); self.attn_pool=AttentionPool()
    def forward(self,x): return self.attn_pool(self.norm(self.blocks(self.patch_embed(x)+self.pos_embed)))

class SiglipClassifier(nn.Module):
    def __init__(self): super().__init__(); self.encoder=Encoder(); self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(768,10))
    def forward(self,x): return self.head(self.encoder((x.repeat(1,3,1,1)-.5)/.5))
