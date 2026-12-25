import math

import torch
from torch import nn

class MoEBalanceLoss(nn.Module):
    """
    Input: 
        affinity_scores: [B,T,n_routed_experts], original sigmoid scores
    """
    
    def __init__(self, top_k, alpha=1e-4):
        super().__init__()
        
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative.")
        
        self.top_k = top_k
        self.alpha = alpha
        
    def forward(self, affinity_scores):
        if affinity_scores.ndim != 3:
            raise ValueError("Expected affinity_scores with shape [B,T,E].")
        if not torch.is_floating_point(affinity_scores):
            raise TypeError("affinity_scores must be floating-point scores.")
        
        B, T, n_routed_experts = affinity_scores.shape
        if B == 0 or T == 0 or n_routed_experts == 0:
            raise ValueError("B, T, and the expert count must be nonempty.")
        if self.top_k > n_routed_experts:
            raise ValueError("top_k cannot exceed n_routed_experts.")
        
        #Calculate in float32 without detaching the differentiable scores
        scores = affinity_scores.float()
        
        # alpha=0 disables this term while preserving a zero gradient path.
        if self.alpha == 0:
            return scores.sum() * 0.0
        
        #1. Normalize across ALL routed experts for each token
        #A tiny floor handles sigmoid values rounded to zero by underflow
        min_positive_score = torch.finfo(torch.float32).tiny
        safe_scores = scores.clamp_min(min_positive_score)
        score_sum = safe_scores.sum(dim=-1, keepdim=True)     #[B,T,1]
        normalized_scores = safe_scores / score_sum           #[B,T,E]
        
        #2. P_i = mean for each expert
        p_i = normalized_scores.mean(dim=1)
        
        #Finding top-k ORIGINAL affinities for this loss
        #detach() means we don't calculate gradients through these discrete expert choices.
        selection = torch.topk(scores.detach(), k=self.top_k, dim=-1)
        selected_experts = selection.indices     #[B,T,top_k]
        
        #Keep sequences separate; list each sequence's T*top_k choices
        selected_experts = selected_experts.reshape(B, T * self.top_k)
        
        sequence_counts = torch.zeros(
            (B, n_routed_experts),
            device=scores.device,
            dtype=torch.float32
        )
        assignment_ones = torch.ones_like(
            selected_experts,
            dtype=torch.float32
        )
        sequence_counts.scatter_add_(
            dim=1,
            index=selected_experts,
            src=assignment_ones
        )
        
        # f_i = count_i / ideal_count = N_r*count_i / (K_r*T)
        f_i = (n_routed_experts * sequence_counts) / (self.top_k * T)
        
        #Sum the expert contributions WITHIN each sequence (formula: summation(f_i*p_i))
        # [B,E] * [B,E] -> [B,E] -> [B].
        expert_terms = f_i * p_i
        sequence_losses = expert_terms.sum(dim=-1)    #(loss nikal gya yha tak but multiple batches hai toh mean lenge and then multiply by alpha)
        
        #Average the sequence losses, then apply alpha exactly once
        balance_loss = sequence_losses.mean()
        balance_loss = balance_loss * self.alpha
        
        return balance_loss