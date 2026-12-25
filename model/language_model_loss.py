import torch
from torch import nn
from torch.nn import functional as F

class LanguageModelLoss(nn.Module):
    """
    Inputs:
        logits: [B,T,V]
        target_ids:[B,T]
    """
    def __init__(self, ignore_index=-100):
        super().__init__()
        self.ignore_index = ignore_index
        
    def forward(self, logits, target_ids):
        if logits.ndim != 3:
            raise ValueError("Expected logits with shape [B,T,V].")
        if not torch.is_floating_point(logits):
            raise TypeError("logits must contain floating-point scores.")
        if target_ids.ndim != 2:
            raise ValueError("Expected target_ids with shape [B,T].")
        if target_ids.shape != logits.shape[:2]:
            raise ValueError("logits and target_ids must have matching B,T.")
        if target_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("target_ids must contain integer IDs.")
        if logits.device != target_ids.device:
            raise ValueError("logits and target_ids must be on the same device.")
        
        B, T, V = logits.shape
        if B == 0 or T == 0 or V == 0:
            raise ValueError("B, T, and V must be nonempty.")
        
        #Treat each token position as one vocabulary classification
        logits_flat = logits.reshape(B * T, V)
        
        #Use exactly the same token order for the target IDs
        # [B,T] -> [B*T]
        targets_flat = target_ids.reshape(B * T)
        targets_flat = targets_flat.long()
        
        #Calculate the loss in float32 for numerical stability
        logits_float = logits_flat.float()
        
        #For a supervised token with target y and logits z
        #loss_token = -log(softmax(z)[y])
        #Pytorch evaluates cross-entropy stably from RAW logits
        loss_sum = F.cross_entropy(
            input=logits_float,
            target=targets_flat,
            ignore_index=self.ignore_index,
            reduction="sum"
        )
        
        #Count the positions that actually have a supervised target
        # Each True contributes 1; each ignored position contributes 0.
        valid_targets = targets_flat != self.ignore_index
        num_valid_targets = valid_targets.sum()
        
        normalizer = num_valid_targets.clamp_min(1)
        loss = loss_sum / normalizer
        
        return loss