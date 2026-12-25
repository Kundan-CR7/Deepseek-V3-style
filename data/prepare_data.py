import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from config.config import Config


def write_token_file(stories, tokenizer, output_path, token_limit, text_column):
    """Write a prefix of tokenized stories, using two bytes per token.

    File contents: encode(story_1), EOS, encode(story_2), EOS, ...
    The token limit may cut the final story before its EOS.
    No padding, sequence chunks, or target shifting happens here.
    """
    if token_limit <= 0:
        raise ValueError("token_limit must be positive.")

    tokens_written = 0

    with output_path.open("wb") as file, tqdm(
        total=token_limit,
        desc=output_path.stem,
        unit="token",
        unit_scale=True,
    ) as progress:
        for story in stories:
            text = story[text_column]
            if not isinstance(text, str):
                raise TypeError("Each story must contain a text string.")
            if not text.strip():
                continue

            # Tokenize the whole story; training windows are created later.
            token_ids = tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )

            # Explicit story boundary; GPT-2's EOS token ID is 50256.
            token_ids.append(tokenizer.eos_token_id)

            # Never write more than token_limit tokens in total.
            token_ids = token_ids[: token_limit - tokens_written]

            # <u2 = little-endian, unsigned, 2-byte integers (0 to 65535).
            # Store IDs compactly; the batch loader will convert to torch.long.
            np.asarray(token_ids, dtype="<u2").tofile(file)
            tokens_written += len(token_ids)
            progress.update(len(token_ids))

            if tokens_written == token_limit:
                break

    return tokens_written


def prepare_data(config):
    """Prepare separate token files and save the matching tokenizer."""
    output_dir = Path(config.data_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} already exists. Reuse it, or choose a new data_dir."
        )
    if config.train_split == config.validation_split:
        raise ValueError("Training and validation must use different splits.")
    if min(config.train_token_limit, config.validation_token_limit) < (
        config.max_seq_len + 1
    ):
        raise ValueError("Each token limit must allow at least T+1 tokens.")

    # Resolve exact source versions, then load those same versions below.
    api = HfApi()
    tokenizer_revision = api.model_info(config.tokenizer_name).sha
    dataset_revision = api.dataset_info(config.dataset_name).sha
    if not tokenizer_revision or not dataset_revision:
        raise RuntimeError("Could not determine the source versions.")

    # Load only a tokenizer. This does not load pretrained model weights.
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer_name,
        revision=tokenizer_revision,
    )

    if len(tokenizer) != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match config.vocab_size.")
    if len(tokenizer) > 65_536:
        raise ValueError("This tokenizer needs a wider integer file format.")
    if tokenizer.eos_token_id is None or not (
        0 <= tokenizer.eos_token_id < len(tokenizer)
    ):
        raise ValueError("The tokenizer must have a valid EOS token ID.")

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # Publish the final folder only when BOTH splits are ready.
    # Ordinary failures clean up the temporary folder automatically.
    with TemporaryDirectory(
        prefix=output_dir.name + "-", dir=output_dir.parent
    ) as temporary_dir:
        preparation_dir = Path(temporary_dir)
        tokenizer.save_pretrained(preparation_dir / "tokenizer")
        token_counts = {}

        for name, split, token_limit in (
            ("train", config.train_split, config.train_token_limit),
            ("validation", config.validation_split, config.validation_token_limit),
        ):
            # Streaming reads examples progressively; no full dataset load.
            # Keep the source order; the training loader will shuffle chunks.
            stories = load_dataset(
                config.dataset_name,
                revision=dataset_revision,
                split=split,
                streaming=True,
            )

            token_counts[name] = write_token_file(
                stories=stories,
                tokenizer=tokenizer,
                output_path=preparation_dir / f"{name}.bin",
                token_limit=token_limit,
                text_column=config.text_column,
            )

            # A T-token input needs T+1 stored tokens for its shifted targets.
            if token_counts[name] < config.max_seq_len + 1:
                raise ValueError(f"The {name} split has fewer than T+1 tokens.")

        # Binary files have no header: save their format and counts separately.
        metadata = {
            "dataset_name": config.dataset_name,
            "dataset_revision": dataset_revision,
            "tokenizer_name": config.tokenizer_name,
            "tokenizer_revision": tokenizer_revision,
            "vocab_size": len(tokenizer),
            "eos_token_id": tokenizer.eos_token_id,
            "dtype": "<u2",
            "text_column": config.text_column,
            "train_split": config.train_split,
            "validation_split": config.validation_split,
            "train_token_limit": config.train_token_limit,
            "validation_token_limit": config.validation_token_limit,
            "train_tokens": token_counts["train"],
            "validation_tokens": token_counts["validation"],
            "library_versions": {
                name: version(name)
                for name in ("datasets", "transformers", "tokenizers", "numpy")
            },
        }
        (preparation_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        preparation_dir.rename(output_dir)

    print(f"Prepared token files and tokenizer in {output_dir.resolve()}")


if __name__ == "__main__":
    prepare_data(Config())