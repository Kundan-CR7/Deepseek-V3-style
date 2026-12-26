import math

import torch
from torch import nn
from torch.nn import functional as F

from .latent_kv import LatentKVProjection
from .latent_query import LatentQueryProjection
from .rope import RotaryPositionalEmbedding


class LatentAttentionWithRope(nn.Module):
    def __init__(self, d, d_c, d_c_prime, n_h, d_h, d_h_rope, rope_base=10000.0, eps=1e-6, max_seq_len=512):
        super().__init__()
        
        self.d = d
        self.d_c = d_c
        self.d_c_prime = d_c_prime
        self.n_h = n_h
        self.d_h = d_h
        self.d_h_rope = d_h_rope
        self.rope_base = rope_base
        self.eps = eps
        self.max_seq_len = max_seq_len
        
        self.kv_projection = LatentKVProjection(
            d=d,
            d_c=d_c,
            n_h=n_h,
            d_h=d_h,
            eps=eps
        )
        
        self.query_projection = LatentQueryProjection(
            d=d,
            d_c_prime=d_c_prime,
            n_h=n_h,
            d_h=d_h,
            d_h_rope=d_h_rope,
            eps=eps
        )
        
        self.rope = RotaryPositionalEmbedding(
            d_h_rope=d_h_rope,
            base=rope_base,
            max_seq_len=max_seq_len
        )
        
        # W_KR: [d,d_h_rope].
        # K_R = RoPE(X @ W_KR), shared across heads.
        self.W_KR = nn.Parameter(
            torch.randn(d, d_h_rope) * 0.02
        )
        
        # W_O: [n_h*d_h,d].
        # Combines the outputs of all heads.
        self.W_O = nn.Parameter(
            torch.randn(n_h * d_h, d) * 0.02
        )
        
        self.scale = 1.0 / math.sqrt(d_h + d_h_rope)
        
    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.d:
            raise ValueError(
                f"Expected x with shape [B,T,{self.d}]."
            )
            
        B = x.shape[0]
        T = x.shape[1]
        
        if(B == 0 or T == 0):
            raise ValueError(
                "Batch and sequence dimensions must be nonempty."
            )
        
        if(T > self.max_seq_len):
            raise ValueError("The sequence exceeds max_seq_len.")
        
        # 1. c_KV = RMSNorm(X @ W_DKV).
        # [B,T,d] -> [B,T,d_c].
        c_kv = self.kv_projection(x)
        
        # 2. The query module computes:
        #
        # c_Q = RMSNorm(X @ W_DQ)
        # Shape: [B,T,d_c_prime].
        #
        # Q_C = c_Q @ W_UQ
        # Shape: [B,T,n_h*d_h].
        #
        # Q_R_features = c_Q @ W_QR
        # Shape: [B,T,n_h*d_h_rope].
        c_q, q_c, q_r_features = self.query_projection(x)
        
        
        #Separate the content-query heads and move the head axis before the token axis.
        # [B,T,n_h*d_h] -> [B,T,n_h,d_h] -> [B,n_h,T,d_h].
        q_c = q_c.reshape(B, T, self.n_h, self.d_h).transpose(1,2)
        
        #Same for q_r_features
        q_r_features = q_r_features.reshape(
            B, T, self.n_h, self.d_h_rope
        )
        
        q_r = self.rope(q_r_features, start_pos=0)
        
        # [B,T,n_h,d_h_rope] -> [B,n_h,T,d_h_rope].
        q_r = q_r.transpose(1,2)
        
        k_r_features = x @ self.W_KR
        k_r = self.rope(k_r_features, start_pos=0)
        
        #Arrange the key-projection weights by head.
        # [d_c,n_h*d_h] -> [d_c,n_h,d_h].
        W_UK_heads = self.kv_projection.W_UK.reshape(
            self.d_c, self.n_h, self.d_h
        )
        
        
        # [d_c,n_h,d_h] -> [n_h,d_h,d_c].
        W_UK_transposed = W_UK_heads.permute(1,2,0)
        
        # [B,n_h,T,d_h] @ [n_h,d_h,d_c] -> [B,n_h,T,d_c].  (d_h is absorbed, hume d_c abhi v chaiye Value ke liye)
        q_absorbed = q_c @ W_UK_transposed
        
        #Join content and positional query features.
        # [Q_absorbed | Q_R]
        # Shape: [B,n_h,T,d_c+d_h_rope].
        attention_queries = torch.cat(
            [q_absorbed,q_r],
            dim=-1
        )
        
        #Join compressed KV and positional key features
        # [c_KV | K_R]
        # Shape: [B,T,d_c+d_h_rope].
        attention_keys = torch.cat(
            [c_kv,k_r],
            dim=-1
        )
        
        # [B,T,d_c+d_h_rope] -> [B,n_h,T,d_c+d_h_rope].
        # expand creates a VIEW: every head still reads the SAME compressed keys.
        # Matching head counts lets SDPA consider kernels that reject implicit
        # head broadcasting. The actual backend depends on the GPU and PyTorch.
        attention_keys = attention_keys.unsqueeze(1).expand(-1, self.n_h, -1, -1)
        
        #Attention mixes compressed KV vectors as it values so These are also shared across heads.  Ah @ c_kv @ W_UV so we share across heads
        # [B,T,d_c] -> [B,n_h,T,d_c], also a shared view, not copied KV vectors.
        attention_values = c_kv.unsqueeze(1).expand(-1, self.n_h, -1, -1)
        
        # Result: latent_output [B,n_h,T,d_c].
        latent_output = F.scaled_dot_product_attention(
            query=attention_queries,
            key=attention_keys,
            value=attention_values,
            dropout_p=0.0,
            is_causal=True,
            scale=self.scale
        )
        
        # [d_c,n_h*d_h] -> [d_c,n_h,d_h].
        W_UV_heads = self.kv_projection.W_UV.reshape(
            self.d_c, self.n_h, self.d_h
        )
        
        # [d_c,n_h,d_h] -> [n_h,d_c,d_h].
        W_UV_heads = W_UV_heads.permute(1,0,2)
        
        # O(h) = (A(h) @ c_KV) @ W_UV(h).
        # [B,n_h,T,d_c] @ [n_h,d_c,d_h] -> [B,n_h,T,d_h].
        head_outputs = latent_output @ W_UV_heads
        
        # [B,n_h,T,d_h] -> [B,T,n_h,d_h].
        head_outputs = head_outputs.transpose(1,2)
        
        # [B,T,n_h,d_h] -> [B,T,n_h*d_h].
        concatenated_heads = head_outputs.reshape(
            B, T, self.n_h * self.d_h
        )
        
        # Output = concat_heads(O) @ W_O.
        # [B,T,n_h*d_h] @ [n_h*d_h,d] -> [B,T,d].
        output = concatenated_heads @ self.W_O
        
        return output
