import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        
        if(dim <= 0):
            raise ValueError("dim must be positive.")
        
        if(eps <=0):
            raise ValueError("eps must be positive.")
        
        self.dim = dim
        self.eps = eps
        
        self.gamma = nn.Parameter(torch.ones(dim))
        
    def forward(self, x):
        if(x.ndim < 1 or x.shape[-1] != self.dim):
            raise ValueError(
                f"Expected the last dimension to be {self.dim}."
            )
            
        input_dtype = x.dtype
        
        x_float = x.float()
        
        mean_square = x_float.square().mean(
            dim=-1,
            keepdim=True
        )
        
        inverse_rms = torch.rsqrt(mean_square + self.eps)
        
        x_normalized = x_float * inverse_rms
        
        output = x_normalized * self.gamma.float()       
        
        return output.to(input_dtype)
