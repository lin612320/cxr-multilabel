"""Minimal deterministic PyTorch inference for the Round E DINOv2 classifier.
Architecture reference: DINOv2 and timm (Apache-2.0); no hub/network use at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
class PatchEmbed(nn.Module):
    def __init__(self): super().__init__(); self.proj=nn.Conv2d(3,768,14,14)
    def forward(self,x): return self.proj(x).flatten(2).transpose(1,2)
class LayerScale(nn.Module):
    def __init__(self): super().__init__(); self.gamma=nn.Parameter(torch.ones(768))
    def forward(self,x): return x*self.gamma
class Attention(nn.Module):
    def __init__(self):
        super().__init__(); self.qkv=nn.Linear(768,2304); self.proj=nn.Linear(768,768)
    def forward(self,x):
        b,n,c=x.shape; q,k,v=self.qkv(x).reshape(b,n,3,12,64).permute(2,0,3,1,4).unbind(0); x=F.scaled_dot_product_attention(q,k,v,dropout_p=0.); return self.proj(x.transpose(1,2).reshape(b,n,c))
class Mlp(nn.Module):
    def __init__(self): super().__init__(); self.fc1=nn.Linear(768,3072); self.fc2=nn.Linear(3072,768)
    def forward(self,x): return self.fc2(F.gelu(self.fc1(x)))
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.norm1=nn.LayerNorm(768,eps=1e-6); self.attn=Attention(); self.ls1=LayerScale(); self.norm2=nn.LayerNorm(768,eps=1e-6); self.mlp=Mlp(); self.ls2=LayerScale()
    def forward(self,x): x=x+self.ls1(self.attn(self.norm1(x))); return x+self.ls2(self.mlp(self.norm2(x)))
class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.cls_token=nn.Parameter(torch.zeros(1,1,768)); self.reg_token=nn.Parameter(torch.zeros(1,4,768)); self.pos_embed=nn.Parameter(torch.zeros(1,576,768)); self.patch_embed=PatchEmbed(); self.blocks=nn.Sequential(*[Block() for _ in range(12)]); self.norm=nn.LayerNorm(768,eps=1e-6)
    def forward_features(self,x):
        x=self.patch_embed(x)+self.pos_embed; x=torch.cat([self.cls_token.expand(len(x),-1,-1),self.reg_token.expand(len(x),-1,-1),x],dim=1); return self.norm(self.blocks(x))
class DinoClassifier(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder=Encoder(); self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(1536,10)); self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1)); self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1))
    def forward(self,x):
        x=F.interpolate(x,size=(336,336),mode='bilinear',align_corners=False).repeat(1,3,1,1); f=self.encoder.forward_features((x-self.rgb_mean)/self.rgb_std); return self.head(torch.cat([f[:,0],f[:,5:].mean(1)],dim=1))
