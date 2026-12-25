import torch
from torch import nn
from torch.nn import functional as F

class SwiGLU(nn.Module):
    #Feed-forward network used inside an expert. output = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
    def __init__(self, d, d_ff):
        super().__init__()
        
        if(d <= 0 or d_ff <= 0):
            raise ValueError("d and d_ff must be positive.")
        
        self.d = d
        self.d_ff = d_ff
        
        #Gate branch: [d, d_ff]
        # G = X @ W_gate
        self.W_gate = nn.Parameter(
            torch.randn(d, d_ff) * 0.02
        )
        
        #Gate branch: [d, d_ff]
        # U= X @ W_up
        self.W_up = nn.Parameter(
            torch.randn(d, d_ff) * 0.02
        )
        
        # Output projection: [d_ff,d].
        # Returns the intermediate features to width d.
        self.W_down = nn.Parameter(
            torch.randn(d_ff, d) * 0.02
        )
    
    def forward(self, x):
        if x.ndim not in (2, 3) or x.shape[-1] != self.d:
            raise ValueError(
                f"Expected x with shape [B,T,{self.d}] "
                f"or [N,{self.d}]."
            )
            
        #Compute the gate branch and apply SiLU to each gate feature.
        gate_features = x @ self.W_gate
        activated_gate = F.silu(gate_features)
        
        #Compute the second feature representation
        up_features = x @ self.W_up
        
        #Multiply corresponding features.
        gate_features = activated_gate * up_features
        
        #Project back to the input/output width
        output = gate_features @ self.W_down
        
        return output