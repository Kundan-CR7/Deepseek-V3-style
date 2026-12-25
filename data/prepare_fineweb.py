"""Prepare FineWeb-Edu on CPU, resuming at saved Parquet row-group boundaries.

The output is train.bin, validation.bin, tokenizer/, preparation.json, and
metadata.json. metadata.json is published ONLY when both token budgets are met.
Never run two preparation processes against the same output directory.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

from config.pretrain_config import PretrainConfig


def write_json(path, value):
    """Publish a complete progress record after the binary files are flushed."""
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary_path.replace(path)


def document_split(text, modulus):
    # Equivalent whitespace produces the same split, even in another file.
    # This prevents exact normalized copies crossing train/validation.
    # It does not remove near-duplicates or deduplicate the training corpus.
    normalized_text = " ".join(text.split())
    digest = hashlib.sha256(normalized_text.encode("utf-8")).digest()
    return "validation" if int.from_bytes(digest[:8], "big") % modulus == 0 else "train"


def preparation_settings(config):
    return {
        "format_version": 1,
        "dataset_name": config.dataset_name,
        "dataset_config": config.dataset_config,
        "tokenizer_name": config.tokenizer_name,
        "vocab_size": config.vocab_size,
        "train_token_limit": config.train_token_limit,
        "validation_token_limit": config.validation_token_limit,
        "validation_hash_modulus": config.validation_hash_modulus,
        "split_rule": "sha256-normalized-whitespace-first8-big-endian-modulus-v1",
        "dtype": "<u2",
    }


def write_document_batch(texts, tokenizer, files, state):
    """Choose the split first; then batch-tokenize only needed documents."""
    settings = state["settings"]
    for split in ("train", "validation"):
        limit = settings[f"{split}_token_limit"]
        if state[f"{split}_tokens"] >= limit:
            continue
        selected = [
            text for text in texts if isinstance(text, str) and text.strip()
            and document_split(text, settings["validation_hash_modulus"]) == split
        ]
        if not selected:
            continue
        encoded = tokenizer(
            selected, add_special_tokens=False, truncation=False,
            return_attention_mask=False, return_token_type_ids=False, verbose=False,
        )["input_ids"]
        for token_ids in encoded:
            token_ids.append(tokenizer.eos_token_id)  # Document boundary.
            remaining = limit - state[f"{split}_tokens"]
            token_ids = token_ids[:remaining]  # Only the final document may be cut.
            if not token_ids:
                break
            if min(token_ids) < 0 or max(token_ids) >= settings["vocab_size"]:
                raise ValueError("Tokenizer emitted an invalid token ID.")
            np.asarray(token_ids, dtype="<u2").tofile(files[split])
            state[f"{split}_tokens"] += len(token_ids)
            state[f"{split}_documents"] += 1


def budgets_met(state):
    return all(state[f"{s}_tokens"] == state["settings"][f"{s}_token_limit"]
               for s in ("train", "validation"))


def save_progress(output_dir, files, state):
    # Write tokens BEFORE advancing the cursor. After a crash, bytes beyond
    # these committed counts are discarded and that row group is replayed.
    for file in files.values():
        file.flush()
        os.fsync(file.fileno())
    write_json(output_dir / "preparation.json", state)


def restore_preparation(previous_dir, output_dir):
    """Copy saved CPU-notebook output before appending in a new session."""
    previous_dir = Path(previous_dir)
    if output_dir.exists():
        raise FileExistsError("Output exists; omit --resume-from to resume it in place.")
    if not (previous_dir / "preparation.json").is_file():
        raise FileNotFoundError("--resume-from must contain preparation.json.")
    # Copy progress LAST so an interrupted copy cannot look resumable.
    output_dir.mkdir(parents=True)
    for name in ("train.bin", "validation.bin"):
        shutil.copy2(previous_dir / name, output_dir / name)
    shutil.copytree(previous_dir / "tokenizer", output_dir / "tokenizer")
    if (previous_dir / "metadata.json").exists():
        shutil.copy2(previous_dir / "metadata.json", output_dir / "metadata.json")
    shutil.copy2(previous_dir / "preparation.json", output_dir / "preparation.json")


def prepare_fineweb(config, session_hours=9.0, resume_from=None):
    if not math.isfinite(session_hours) or session_hours <= 0:
        raise ValueError("session_hours must be finite and positive.")
    if config.dataset_config != "sample-10BT":
        raise ValueError("This preparer expects FineWeb-Edu sample-10BT.")
    if min(config.train_token_limit, config.validation_token_limit) < config.max_seq_len + 1:
        raise ValueError("Each split needs at least T+1 tokens.")
    if config.validation_hash_modulus < 2:
        raise ValueError("The holdout modulus must be at least two.")
    deadline = time.monotonic() + session_hours * 3600
    output_dir = Path(config.data_dir)
    if resume_from is not None:
        restore_preparation(resume_from, output_dir)
    settings = preparation_settings(config)
    progress_path = output_dir / "preparation.json"

    if progress_path.exists():
        state = json.loads(progress_path.read_text())
        if state["settings"] != settings:
            raise ValueError("Preparation settings changed; use a new output directory.")
        if (output_dir / "metadata.json").exists():
            for split in ("train", "validation"):
                if (output_dir / f"{split}.bin").stat().st_size != state[f"{split}_tokens"] * 2:
                    raise ValueError("Completed token file size is incorrect.")
            print(f"Already complete: {output_dir.resolve()}", flush=True)
            return True
        for name in ("transformers", "tokenizers"):
            if state["library_versions"][name] != version(name):
                raise ValueError(f"Resume with {name}=={state['library_versions'][name]}.")
        tokenizer = AutoTokenizer.from_pretrained(output_dir / "tokenizer", local_files_only=True)
    else:
        if output_dir.exists():
            raise FileExistsError("Output exists without progress; choose a new empty directory.")
        api = HfApi()
        dataset_revision = api.dataset_info(config.dataset_name).sha
        tokenizer_revision = api.model_info(config.tokenizer_name).sha
        if not dataset_revision or not tokenizer_revision:
            raise RuntimeError("Could not pin the source revisions.")
        source_files = sorted(
            name for name in api.list_repo_files(config.dataset_name, repo_type="dataset",
                                                  revision=dataset_revision)
            if name.startswith("sample/10BT/") and name.endswith(".parquet")
        )
        if not source_files:
            raise ValueError("No sample-10BT Parquet files were found.")
        tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, revision=tokenizer_revision)
        output_dir.mkdir(parents=True)
        tokenizer.save_pretrained(output_dir / "tokenizer")
        state = {
            "settings": settings, "dataset_revision": dataset_revision,
            "tokenizer_revision": tokenizer_revision, "source_files": source_files,
            "file_index": 0, "row_group": 0,
            "train_tokens": 0, "validation_tokens": 0,
            "train_documents": 0, "validation_documents": 0,
            "library_versions": {name: version(name) for name in
                                 ("transformers", "tokenizers", "numpy", "pyarrow", "huggingface_hub")},
        }
        write_json(progress_path, state)

    if len(tokenizer) != config.vocab_size or len(tokenizer) > 65_536:
        raise ValueError("Tokenizer vocabulary is incompatible with uint16/model settings.")
    if tokenizer.eos_token_id is None or not 0 <= tokenizer.eos_token_id < len(tokenizer):
        raise ValueError("A valid EOS token is required.")

    with ExitStack() as stack:
        files = {}
        for split in ("train", "validation"):
            path = output_dir / f"{split}.bin"
            committed_bytes = state[f"{split}_tokens"] * 2
            if not path.exists() and committed_bytes == 0:
                path.touch()
            if not path.exists() or path.stat().st_size < committed_bytes:
                raise ValueError(f"{path} is shorter than its saved progress.")
            file = stack.enter_context(path.open("r+b"))
            file.truncate(committed_bytes)  # Remove any uncommitted partial row group.
            file.seek(committed_bytes)
            files[split] = file

        while not budgets_met(state) and state["file_index"] < len(state["source_files"]):
            if time.monotonic() >= deadline:
                break
            source_file = state["source_files"][state["file_index"]]
            print(f"Reading {source_file}, row group {state['row_group']}", flush=True)
            # Keep only one raw Parquet file (~2GB) in temporary storage.
            # Completed files are removed, instead of caching the whole corpus.
            with TemporaryDirectory(prefix="fineweb-source-") as temporary_dir:
                local_file = hf_hub_download(
                    repo_id=config.dataset_name, repo_type="dataset", filename=source_file,
                    revision=state["dataset_revision"], local_dir=temporary_dir,
                )
                with pq.ParquetFile(local_file) as parquet:
                    while state["row_group"] < parquet.num_row_groups and not budgets_met(state):
                        if time.monotonic() >= deadline:
                            break
                        for batch in parquet.iter_batches(
                            batch_size=64, row_groups=[state["row_group"]], columns=["text"],
                        ):
                            write_document_batch(batch.column(0).to_pylist(), tokenizer, files, state)
                            if budgets_met(state):
                                break
                        state["row_group"] += 1
                        save_progress(output_dir, files, state)
                        print(f"train={state['train_tokens']:,}/{config.train_token_limit:,}; "
                              f"validation={state['validation_tokens']:,}/{config.validation_token_limit:,}",
                              flush=True)
                    if state["row_group"] == parquet.num_row_groups:
                        state["file_index"] += 1
                        state["row_group"] = 0
                        save_progress(output_dir, files, state)

        save_progress(output_dir, files, state)

    if not budgets_met(state):
        if state["file_index"] == len(state["source_files"]):
            raise RuntimeError("Source exhausted before the requested token budgets were reached.")
        print("Preparation paused safely. Preserve this folder and resume it next session.", flush=True)
        return False

    metadata = {
        **settings, "dataset_revision": state["dataset_revision"],
        "tokenizer_revision": state["tokenizer_revision"],
        "eos_token_id": tokenizer.eos_token_id,
        "train_tokens": state["train_tokens"], "validation_tokens": state["validation_tokens"],
        "train_documents": state["train_documents"], "validation_documents": state["validation_documents"],
        "library_versions": state["library_versions"],
        "token_file_sha256": {},
    }
    for split in ("train", "validation"):
        with (output_dir / f"{split}.bin").open("rb") as file:
            metadata["token_file_sha256"][split] = hashlib.file_digest(file, "sha256").hexdigest()
    write_json(output_dir / "metadata.json", metadata)
    print(f"COMPLETE: {output_dir.resolve()}; ready to attach to the GPU notebook.", flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", help="Writable folder for prepared tokens and progress.")
    parser.add_argument("--resume-from", help="Previous CPU-notebook output folder to copy and continue.")
    parser.add_argument("--session-hours", type=float, default=9.0,
                        help="Stop between row groups after this many hours; default 9.")
    arguments = parser.parse_args()
    config = PretrainConfig()
    if arguments.output_dir:
        config.data_dir = arguments.output_dir
    prepare_fineweb(config, arguments.session_hours, arguments.resume_from)
