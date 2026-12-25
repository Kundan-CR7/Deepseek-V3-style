import torch
from torch import nn

from .rms_norm import RMSNorm
from .latent_attention_rope import LatentAttentionWithRope
from .swiglu import SwiGLU
from .deepseek_moe import DeepSeekMoE

class DeepSeekBlock(nn.Module):
    # X_attention = X + MLA(RMSNorm_attention(X))
    # Y = X_attention + FFN(RMSNorm_ffn(X_attention))
    
    def __init__(self, d, d_c, d_c_prime, n_h, d_h, d_h_rope, d_ff, n_routed_experts, top_k, use_moe=True, n_shared_experts=1, route_scale=1.0, rope_base=10000.0, eps=1e-6, max_seq_len=512):
        super().__init__()
        self.d = d
        self.d_c = d_c
        self.d_c_prime = d_c_prime
        self.n_h = n_h
        self.d_h = d_h
        self.d_h_rope = d_h_rope
        self.d_ff = d_ff
        self.n_routed_experts = n_routed_experts
        self.top_k = top_k
        self.use_moe = use_moe
        self.n_shared_experts = n_shared_experts
        self.route_scale = route_scale
        self.rope_base = rope_base
        self.eps = eps
        self.max_seq_len = max_seq_len
        
        #Normalize the d features of each token before attention
        #This norm has its own learned gamma: [d]
        self.attention_norm = RMSNorm(dim=d, eps=eps)
        
        #Reuse our absorbed MLA without changing its internal calculation
        self.attention_layer = LatentAttentionWithRope(
            d=d,
            d_c=d_c,
            d_c_prime=d_c_prime,
            n_h=n_h,
            d_h=d_h,
            d_h_rope=d_h_rope,
            rope_base=rope_base,
            eps=eps,
            max_seq_len=max_seq_len
        )
        
        # A separate norm for the features entering the feed-forward layer.
        # Its learned gamma is independent of attention_norm.gamma.
        self.feed_forward_norm = RMSNorm(dim=d, eps=eps)
        
        if(self.use_moe):
            #Shared experts plus the selected routed experts
            self.feed_forward_layer = DeepSeekMoE(
                d=d,
                d_ff=d_ff,
                n_routed_experts=n_routed_experts,
                top_k=top_k,
                n_shared_experts=n_shared_experts,
                route_scale=route_scale
            )
        else:
            #One dense network processes every token; no expert routing
            self.feed_forward_layer = SwiGLU(d=d, d_ff=d_ff)
            
    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.d:
            raise ValueError(f"Expected x with shape [B,T,{self.d}].")
        
        # X_attention = X + MLA(RMSNorm_attention(X))
        x_after_attention = x + self.attention_layer(self.attention_norm(x))

        #Normalize FFN input
        normalized_feed_forward_input = self.feed_forward_norm(x_after_attention)
        
        #Transform each token's features with the chosen FFN
        if(self.use_moe):
            feed_forward_output, affinity_scores, expert_counts = self.feed_forward_layer(normalized_feed_forward_input)
        else:
            feed_forward_output = self.feed_forward_layer(normalized_feed_forward_input)
            affinity_scores = None
            expert_counts = None
        
        # Y = x_after_attention + feed_forward_output
        output = x_after_attention + feed_forward_output
        
        return output, affinity_scores, expert_counts
        
        