import math
import torch 
from torch import nn

from .moe_router import MoERouter
from .swiglu import SwiGLU

class DeepSeekMoE(nn.Module):
    """
    Input:
        x: [B,T,d], with no padded token positions.
    Returns:
        output:          [B,T,d], the combined expert contribution.
        affinity_scores: [B,T,n_routed_experts], for a later balancing loss.
        expert_counts:   [n_routed_experts], assignments in this call.
    """
    def __init__(self, d, d_ff, n_routed_experts, top_k, n_shared_experts=1, route_scale=1.0):
        super().__init__()
        
        if d <= 0 or d_ff <= 0:
            raise ValueError("d and d_ff must be positive.")
        if n_shared_experts < 0:
            raise ValueError("n_shared_experts must be nonnegative.")
        if not math.isfinite(route_scale) or route_scale < 0:
            raise ValueError("route_scale must be finite and nonnegative.")
        
        self.d = d
        self.d_ff = d_ff
        self.n_routed_experts = n_routed_experts
        self.top_k = top_k
        self.n_shared_experts = n_shared_experts
        self.route_scale = route_scale
        
        self.router = MoERouter(d=d, n_routed_experts=n_routed_experts, top_k=top_k)
        
        #ModuleList registers every expert's parameters with PyTorch
        #Create a fresh SwiGLU instance for each expert: separate weights
        self.routed_experts = nn.ModuleList(
            SwiGLU(d=d, d_ff=d_ff) for expert_id in range(n_routed_experts)
        )
        
            
        #Every shared expert processes every token
        self.shared_experts = nn.ModuleList(
            SwiGLU(d=d, d_ff=d_ff) for expert_id in range(n_shared_experts)
        )
        
    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.d:
            raise ValueError(f"Expected x with shape [B,T,{self.d}].")
        
        B = x.shape[0]
        T = x.shape[1]
        
        if B == 0 or T == 0:
            raise ValueError("Batch and sequence dimensions must be nonempty.")
        
        N = B * T
        x_flat = x.reshape(N, self.d)
        
        expert_indices, routing_weights, affinity_scores = self.router(x_flat)
        
        #Accumulate expert contributions in float32 for stable summation
        #These are temporary output tensors, not persistent caches
        shared_output = torch.zeros(
            (N, self.d),
            device=x.device,
            dtype=torch.float32
        )
        
        routed_output = torch.zeros_like(shared_output)
        
        #Shared contribution sum
        for expert in self.shared_experts:
            shared_output += expert(x_flat).float()
            
        #Process only the tokens assigned to each routed expert.
        for expert_id, expert in enumerate(self.routed_experts):
            selected_for_expert = expert_indices == expert_id   #[N, top_k]
            
            #Two index vectors, each with one entry per assigned token:
            #token_indices identifies its position in the top_k list
            token_indices, selection_positions = torch.where(
                selected_for_expert
            )
            
            if(token_indices.numel() == 0):
                continue    #This expert has no assigned tokens in this call
            
            #gather those tokens which will be attended by this expert.
            #[N,d] -> [Number_of_assigned_tokens,d]
            expert_input = x_flat.index_select(
                dim=0,
                index=token_indices
            )
            
            expert_output = expert(expert_input)
            
            expert_weights = routing_weights[
                token_indices, selection_positions
            ]
            
            #[number_of_assigned_tokens,1]
            expert_weights = expert_weights.unsqueeze(-1)
            
            #Multiply each output vector by its token's routing weight
            weighted_output = expert_output.float() * expert_weights
            
            #Add results back at their original token positions
            routed_output.index_add_(
                dim=0, 
                index=token_indices, 
                source=weighted_output
            )
            
        routed_output = routed_output * self.route_scale
        
        output = shared_output + routed_output
        output = output.reshape(B, T, self.d)
        output = output.to(x.dtype)
        
        #Count token/expert assignments, including zero-count experts
        all_selected_experts = expert_indices.reshape(-1)    # [N,top_k] -> [N*top_k]
        expert_counts = torch.bincount(
            all_selected_experts, 
            minlength=self.n_routed_experts
        )
        
        #Restore sequence boundaries for the later sequence-balancing loss
        affinity_scores = affinity_scores.reshape(
            B, T, self.n_routed_experts
        )
        
        #Bias updates happen after a training step, outside forward
        # The transformer block will add the residual connection once
        return output, affinity_scores, expert_counts
        