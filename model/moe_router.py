import math

import torch
from torch import nn

class MoERouter(nn.Module):
    #Returns expert_indices [B,T,top_k] (integer experts ids)
    def __init__(self, d, n_routed_experts, top_k):
        super().__init__()
        
        if d <= 0 or n_routed_experts <= 0:
            raise ValueError(
                "d and n_routed_experts must be positive."
            )

        if not 1 <= top_k <= n_routed_experts:
            raise ValueError(
                "top_k must be between 1 and n_routed_experts."
            )
        
        self.d = d
        self.n_routed_experts = n_routed_experts
        self.top_k = top_k
        
        #Shape: [d, n_routed_experts]  (X @ W_router)
        self.W_router = nn.Parameter(
            torch.randn(d, n_routed_experts) * 0.02
        )
        
        #One balancing bias b_i per expert, initially zero (it will be trained using expert load-balancing rule instead of backpropagation)
        self.register_buffer(
            "expert_bias",
            torch.zeros(n_routed_experts)
        )
        
    def forward(self, x):
        if x.ndim not in (2, 3) or x.shape[-1] != self.d:
            raise ValueError(
                f"Expected x with shape [B,T,{self.d}] "
                f"or [N,{self.d}]."
            )
            
        #make routing decisions in float32, even if surrounding operations use mixed precision. Disabling autocast does NOT disable gradients.
        with(torch.autocast(device_type=x.device.type, enabled=False)):
            x_float = x.float()
            W_router_float = self.W_router.float()
            
            #Calculate raw token-to-expert scores
            router_logits = x_float @ W_router_float
            
            #Convert logits into affinity scores using Sigmoid function (values are between 0 and 1)
            affinity_scores = torch.sigmoid(router_logits)
            
            #Add b_i 
            selection_scores = (
                affinity_scores + self.expert_bias.float()
            )
            
            #Choose top_k experts for each token and We use the indices as expert IDs.
            selection = torch.topk(
                selection_scores,
                k=self.top_k,
                dim=-1
            )
            
            expert_indices = selection.indices # [B,T,top_k]
            
            #Retrieve the ORIGINAL affinities of those experts, Do not use the biased selection scores as mixture weights.
            selected_affinities = torch.gather(
                affinity_scores,
                dim=-1,
                index=expert_indices
            )
            
            #Numerical safeguard (As very negative logits can round sigmoid to zero. So keep the selected scores positive before dividing by their sum)
            min_positive_score = torch.finfo(torch.float32).tiny
            
            selected_affinities = selected_affinities.clamp_min(
                min_positive_score
            )
            
            #Sum affinities over the SELECTED experts. [B,T,top_k] -> [B,T,1].
            affinity_sum = selected_affinities.sum(
                dim=-1,
                keepdim=True
            )
            
            routing_weights = selected_affinities / affinity_sum
            
            return expert_indices, routing_weights, affinity_scores
        
    def update_expert_bias(self, expert_counts, bias_update_speed):
        """Adjust the balancing bias once after a completed training step.

        expert_counts[i]: assignments to expert i across the whole step.
        Accumulate counts across microbatches before calling this method.
        bias_update_speed is the small adjustment magnitude, gamma.
        """
        if not self.training:
            return

        if expert_counts.ndim != 1:
            raise ValueError("expert_counts must be a one-dimensional tensor.")
        if expert_counts.shape[0] != self.n_routed_experts:
            raise ValueError("Provide one count per routed expert.")
        if not math.isfinite(bias_update_speed) or bias_update_speed < 0:
            raise ValueError("bias_update_speed must be finite and nonnegative.")

        # This bookkeeping update does not use backpropagation.
        with torch.no_grad():
            counts = expert_counts.to(
                device=self.expert_bias.device, dtype=torch.float32
            )
            if not torch.isfinite(counts).all() or (counts < 0).any():
                raise ValueError("Expert counts must be finite and nonnegative.")

            # Average number of assignments per expert.
            average_count = counts.mean()

            # Underused expert: +1. Overused expert: -1. Equal load: 0.
            update_direction = torch.sign(average_count - counts)

            # b_i <- b_i + gamma * sign(average_count - count_i).
            bias_change = bias_update_speed * update_direction
            self.expert_bias.add_(bias_change)