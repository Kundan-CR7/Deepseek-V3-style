import torch
from torch import nn

from .rms_norm import RMSNorm


class LatentKVProjection(nn.Module):
    def __init__(self, d, d_c, n_h, d_h, eps=1e-6):
        super().__init__()
        
        if(min(d,d_c,n_h,d_h) <= 0):
            raise ValueError(
                "d, d_c, n_h, and d_h must be positive."
            )
            
        self.d = d
        self.d_c = d_c
        self.n_h = n_h
        self.d_h = d_h
        
        self.W_DKV = nn.Parameter(
            torch.randn(d, d_c) * 0.02
        )
        
        self.kv_norm = RMSNorm(d_c, eps=eps)
        
        self.W_UK = nn.Parameter(
            torch.randn(d_c, n_h * d_h) * 0.02
        )
        
        self.W_UV = nn.Parameter(
            torch.randn(d_c, n_h * d_h) * 0.02
        )
        
    def compress(self, x):
        if(x.ndim != 3 or x.shape[-1] != self.d) :
            raise ValueError(
                f"Expected x with shape [B,T,{self.d}]."
            )
        
        c_kv_raw = x @ self.W_DKV
        
        c_kv = self.kv_norm(c_kv_raw)
        
        return c_kv
    
    def forward(self, x):
        return self.compress(x)
            
        