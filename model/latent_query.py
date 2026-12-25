import torch
from torch import nn

from .rms_norm import RMSNorm


class LatentQueryProjection(nn.Module):
    def __init__(self, d, d_c_prime, n_h, d_h, d_h_rope, eps=1e-6):
        super().__init__()
        
        if(min(d, d_c_prime, n_h, d_h, d_h_rope) <= 0):
            raise ValueError(
                "All feature widths and n_h must be positive."
            )
            
        if(d_h_rope % 2 != 0):
            raise ValueError(
                "d_h_rope must be even for RoPE coordinate pairs."
            )
            
        self.d = d
        self.d_c_prime = d_c_prime
        self.n_h = n_h
        self.d_h = d_h
        self.d_h_rope = d_h_rope
        self.eps = eps
        
        self.W_DQ = nn.Parameter(
            torch.randn(d, d_c_prime) * 0.02
        )
        
        self.q_norm = RMSNorm(d_c_prime, eps=eps)
        
        self.W_UQ = nn.Parameter(
            torch.randn(d_c_prime, n_h * d_h) * 0.02
        )
        
        self.W_QR = nn.Parameter(
            torch.randn(d_c_prime, n_h * d_h_rope) * 0.02
        )
        
    def compress(self, x):
        if(x.ndim != 3 or x.shape[-1] != self.d):
            raise ValueError(
                f"Expected x with shape [B,T,{self.d}]."
            )
            
        c_q_raw = x @ self.W_DQ
        
        c_q = self.q_norm(c_q_raw)
        
        return c_q
    
    def expand(self, c_q):
        if(c_q.ndim != 3 or c_q.shape[-1] != self.d_c_prime):
            raise ValueError(
                f"Expected c_q with shape [B,T,{self.d_c_prime}]."
            )
            
        q_c = c_q @ self.W_UQ
        
        q_r_features = c_q @ self.W_QR
        
        return q_c, q_r_features
    
    def forward(self, x):
        c_q = self.compress(x)
        
        q_c, q_r_features = self.expand(c_q)
        
        return c_q, q_c, q_r_features