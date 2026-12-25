import torch 
from torch import nn
from torch.nn import functional as F

from .rms_norm import RMSNorm
from .transformer_block import DeepSeekBlock

class DeepSeekModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        d,
        n_layers,
        n_dense_layers,
        d_c,
        d_c_prime,
        n_h,
        d_h,
        d_h_rope,
        d_ff_dense,
        d_ff_moe,
        n_routed_experts,
        top_k,
        n_shared_experts=1,
        route_scale=1.0,
        rope_base=10000.0,
        eps=1e-6,
        max_seq_len=512,
    ):
        super().__init__()
        
        if vocab_size <= 0 or d <= 0:
            raise ValueError("vocab_size and d must be positive.")
        if n_layers <= 0:
            raise ValueError("n_layers must be positive.")
        if not 0 <= n_dense_layers <= n_layers:
            raise ValueError("n_dense_layers must be between 0 and n_layers.")
        if d_ff_dense <= 0 or d_ff_moe <= 0:
            raise ValueError("Both feed-forward widths must be positive.")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")
        
        self.vocab_size = vocab_size
        self.d = d
        self.n_layers = n_layers
        self.n_dense_layers = n_dense_layers
        self.max_seq_len = max_seq_len
        
        # W_E: [V,d] Each vocabulary token has one learned feature vector
        self.W_E = nn.Parameter(
            torch.randn(vocab_size, d) * 0.02
        )
        
        #Each layer is a NEW block with its own learned parameters
        self.blocks = nn.ModuleList()
        for layer_index in range(n_layers):
            #Indices 0 to n_dense_layers-1 use dense SwiGLU
            #The remaining blocks use DeepSeekMoE
            use_moe = layer_index >= n_dense_layers
            
            if(use_moe):
                d_ff = d_ff_moe
            else:
                d_ff = d_ff_dense
                
            block = DeepSeekBlock(
                d=d,
                d_c=d_c,
                d_c_prime=d_c_prime,
                n_h=n_h,
                d_h=d_h,
                d_h_rope=d_h_rope,
                d_ff=d_ff,
                n_routed_experts=n_routed_experts,
                top_k=top_k,
                use_moe=use_moe,
                n_shared_experts=n_shared_experts,
                route_scale=route_scale,
                rope_base=rope_base,
                eps=eps,
                max_seq_len=max_seq_len,
            )
            self.blocks.append(block)
        
        #Normalize the final residual-stream features before prediction
        self.final_norm = RMSNorm(dim=d, eps=eps)
        
        self.W_vocab = nn.Parameter(
            torch.randn(d, vocab_size) * 0.02
        )
        
    def forward(self, token_ids):
        if token_ids.ndim != 2:
            raise ValueError("Expected token_ids with shape [B,T].")
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must contain integer IDs.")
        
        B = token_ids.shape[0]
        T = token_ids.shape[1]
        if B == 0 or T == 0:
            raise ValueError("Batch and sequence dimensions must be nonempty.")
        if T > self.max_seq_len:
            raise ValueError("The sequence exceeds max_seq_len.")
        
        #Look up one row W_E for each token ID
        x = F.embedding(token_ids, self.W_E)
        
        #Keep each block's routing information at its own list index
        all_infinity_scores = []
        all_expert_counts = []
        
        #Pass features through the blocks in order
        #X_(l+1) = Block_l(X_l). Shape stays [B,T,d]
        for block in self.blocks:
            x, affinity_scores, expert_counts = block(x)
            all_infinity_scores.append(affinity_scores)
            all_expert_counts.append(expert_counts)
            
        #Normalize features after the LAST block's residual additions
        # X_final = RMSNorm_final(X_L)
        x = self.final_norm(x)
        
        #Produce one score per vocabulary token at EVERY position
        logits = x @ self.W_vocab
        
        return logits, all_infinity_scores, all_expert_counts
        