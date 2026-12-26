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
            
        # Group all token/expert assignments ONCE, instead of calling
        # torch.where separately for every expert (a CUDA synchronization).
        # Flattened assignment j belongs to token j // top_k.
        all_selected_experts = expert_indices.reshape(-1)  # [N*top_k]
        assignment_order = torch.argsort(all_selected_experts, stable=True)
        sorted_token_indices = assignment_order // self.top_k
        sorted_inputs = x_flat.index_select(0, sorted_token_indices)
        sorted_weights = routing_weights.reshape(-1).index_select(0, assignment_order)

        # counts[e] = number of assignments to expert e, including zero.
        # A fixed-size scatter avoids the dynamic output size of bincount.
        expert_counts = torch.zeros(
            self.n_routed_experts, device=x.device, dtype=torch.int64
        ).scatter_add_(0, all_selected_experts, torch.ones_like(all_selected_experts))

        # ONE CPU/GPU synchronization per MoE call. Python needs these small
        # counts to take a contiguous slice for each expert. No tokens are dropped.
        tokens_per_expert = expert_counts.tolist()
        start = 0
        for expert_id, expert in enumerate(self.routed_experts):
            count = tokens_per_expert[expert_id]
            if count == 0:
                continue  # Preserve unused-expert gradients as None for DDP/AdamW.
            end = start + count
            token_indices = sorted_token_indices[start:end]
            expert_input = sorted_inputs[start:end]
            
            expert_output = expert(expert_input)
            
            expert_weights = sorted_weights[start:end]
            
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
            start = end
            
        routed_output = routed_output * self.route_scale
        
        output = shared_output + routed_output
        output = output.reshape(B, T, self.d)
        output = output.to(x.dtype)
        
        #Restore sequence boundaries for the later sequence-balancing loss
        affinity_scores = affinity_scores.reshape(
            B, T, self.n_routed_experts
        )
        
        #Bias updates happen after a training step, outside forward
        # The transformer block will add the residual connection once
        return output, affinity_scores, expert_counts
