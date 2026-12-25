import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenDataset(Dataset):
    """Read prepared tokens and return one next-token training example.

    T = config.max_seq_len; N = number of stored tokens in this split.
    Sample i starts at i*T and reads T+1 tokens.

    Returns two CPU torch.long tensors:
        input_ids:  [T]
        target_ids: [T], shifted one position ahead of input_ids.

    No padding or shuffling happens here. A DataLoader adds the batch axis.
    """

    def __init__(self, config, split):
        super().__init__()

        if split not in ("train", "validation"):
            raise ValueError("split must be 'train' or 'validation'.")
        if not isinstance(config.max_seq_len, int) or config.max_seq_len <= 0:
            raise ValueError("max_seq_len must be a positive integer.")

        self.max_seq_len = config.max_seq_len
        self.vocab_size = config.vocab_size
        data_dir = Path(config.data_dir)
        metadata = json.loads(
            (data_dir / "metadata.json").read_text(encoding="utf-8")
        )

        if metadata["vocab_size"] != self.vocab_size:
            raise ValueError("Prepared vocabulary size does not match the model.")
        if metadata["tokenizer_name"] != config.tokenizer_name:
            raise ValueError("Prepared tokenizer does not match the configuration.")
        if metadata["dtype"] != "<u2":
            raise ValueError("Expected the two-byte integer format from prepare_data.py.")

        self.num_tokens = metadata[f"{split}_tokens"]
        if not isinstance(self.num_tokens, int) or self.num_tokens < (
            self.max_seq_len + 1
        ):
            raise ValueError("The token file must contain at least T+1 tokens.")

        token_path = data_dir / f"{split}.bin"
        # File size = number of tokens * 2 bytes per token.
        if token_path.stat().st_size != self.num_tokens * 2:
            raise ValueError("Token file size does not match metadata.json.")

        # Access slices of the file without loading all tokens into one tensor.
        # mode='r' opens the existing file for reading only.
        self.tokens = np.memmap(
            token_path,
            dtype=metadata["dtype"],
            mode="r",
            shape=(self.num_tokens,),
        )

    def __len__(self):
        # Number of full examples = floor((N-1)/T).
        # One extra token is needed for the final next-token target.
        return (self.num_tokens - 1) // self.max_seq_len

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError("Training example index is out of range.")

        # Sample i starts at i*T, so neighboring chunks share one boundary token.
        start = index * self.max_seq_len

        # Copy only this T+1-token slice into a CPU int64 tensor.
        # The training loop will move complete batches to the correct GPU.
        token_chunk = torch.tensor(
            self.tokens[start : start + self.max_seq_len + 1],
            dtype=torch.long,
            device="cpu",
        )

        # Stored IDs are unsigned, so only the upper vocabulary bound is needed.
        if token_chunk.max().item() >= self.vocab_size:
            raise ValueError("A stored token ID is outside the model vocabulary.")

        # x_t = chunk_t; y_t = chunk_(t+1), for t = 0,...,T-1.
        # Perform the target shift HERE, exactly once.
        input_ids = token_chunk[:-1]
        target_ids = token_chunk[1:].clone()
        # clone() lets us later edit targets without changing the input IDs.

        return input_ids, target_ids