import math

import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, d_h_rope, base=10000.0, max_seq_len=512):
        super().__init__()
        
        if d_h_rope <= 0 or d_h_rope % 2 != 0:
            raise ValueError("d_h_rope must be positive and even.")
        if not math.isfinite(base) or base <= 0:
            raise ValueError("base must be finite and positive.")
        if not isinstance(max_seq_len, int) or max_seq_len <= 0:
            raise ValueError("max_seq_len must be a positive integer.")
        
        self.d_h_rope = d_h_rope
        self.base = base
        self.max_seq_len = max_seq_len
        
        self.cos_table = None
        self.sin_table = None
        
    def _prepare_tables(self, device):
        if(self.cos_table is not None):
            if(self.cos_table.device == device):
                return
        
        with(torch.inference_mode(False)):
            pair_indices = torch.arange(
                self.d_h_rope // 2, device=device, dtype=torch.float32
            )
            
            positions = torch.arange(
                self.max_seq_len, device=device, dtype=torch.float32
            )
            
            exponents = -2.0 * pair_indices / self.d_h_rope
            frequencies = self.base ** exponents
            
            angles = positions.unsqueeze(1) * frequencies.unsqueeze(0)
            
            self.cos_table = torch.cos(angles)
            self.sin_table = torch.sin(angles)
            
    def forward(self, features, start_pos=0):
        if features.ndim not in (3, 4):
            raise ValueError("Expected a 3D key or 4D query tensor.")
        if features.shape[-1] != self.d_h_rope:
            raise ValueError("The last dimension must equal d_h_rope.")
        if not features.is_floating_point():
            raise TypeError("RoPE requires floating-point features.")
        if not isinstance(start_pos, int) or start_pos < 0:
            raise ValueError("start_pos must be a nonnegative integer.")
        
        T = features.shape[1]
        end_pos = start_pos + T
        
        if(end_pos > self.max_seq_len):
            raise ValueError("RoPE position exceeds max_seq_len.")
        
        self._prepare_tables(features.device)
        
        #Cached decoding uses the actual positions, not 0 again.
        cos = self.cos_table[start_pos:end_pos]
        sin = self.sin_table[start_pos:end_pos]
        cos = cos.unsqueeze(0)    # [1,T,d_h_rope/2]
        sin = sin.unsqueeze(0)
        
        if(features.ndim == 4):
            cos = cos.unsqueeze(2)  # [1,T,1,d_h_rope/2]   (multiple heads)
            sin = sin.unsqueeze(2)
            
        features_float = features.float()
        x_coords = features_float[..., 0::2]
        y_coords = features_float[..., 1::2]
        
        # x' = x*cos(angle) - y*sin(angle).
        rotated_x = (x_coords * cos) - (y_coords * sin)
        rotated_y = (x_coords * sin) + (y_coords * cos)
        
        rotated_pairs = torch.stack([rotated_x,rotated_y], dim=-1)
        
        rotated_features = rotated_pairs.flatten(start_dim=-2)
        
        return rotated_features.to(features.dtype)
        