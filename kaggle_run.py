"""Launch one CPU preparation session or one two-T4 training session on Kaggle."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from config.pretrain_config import PretrainConfig


def find_prepared_data(input_dir, config):
    candidates = []
    for path in input_dir.rglob("metadata.json"):
        metadata = json.loads(path.read_text())
        if (metadata.get("dataset_name") == config.dataset_name
                and metadata.get("dataset_config") == config.dataset_config
                and metadata.get("train_tokens") == config.train_token_limit
                and metadata.get("validation_tokens") == config.validation_token_limit
                and (path.parent / "tokenizer").is_dir()):
            candidates.append(path.parent)
    if len(candidates) != 1:
        raise ValueError("Attach exactly ONE completed FineWeb-Edu preparation output. "
                         f"Found {len(candidates)} matching folders.")
    return candidates[0]


def find_checkpoint(input_dir, output_dir, start_new):
    local_checkpoint = output_dir / "latest.pt"
    checkpoints = sorted(input_dir.rglob("latest.pt"))
    if start_new:
        if local_checkpoint.exists() or checkpoints:
            raise ValueError("--start-new requires no existing/attached checkpoint. "
                             "Omit it to resume; detach the pilot output from this notebook.")
        return None
    if local_checkpoint.exists():
        return local_checkpoint
    if len(checkpoints) != 1:
        raise ValueError("Attach exactly ONE previous GPU-run output to resume. "
                         "Use --start-new only for the first FineWeb-Edu run.")
    # train.py checks the exact saved configuration and data metadata before loading.
    return checkpoints[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--session-hours", type=float, default=9.0)
    parser.add_argument("--save-margin-minutes", type=float, default=20.0,
                        help="Training-only reserve for the final checkpoint; default 20.")
    parser.add_argument("--start-new", action="store_true",
                        help="Explicitly start the FIRST FineWeb-Edu training run.")
    parser.add_argument("--stop-after", type=int,
                        help="Optional total-update limit for the initial GPU/resume checks.")
    args = parser.parse_args()
    input_dir, working_dir = Path("/kaggle/input"), Path("/kaggle/working")
    if not input_dir.is_dir() or not working_dir.is_dir():
        raise RuntimeError("This helper is for Kaggle. Use the data/training modules directly locally.")
    config = PretrainConfig()

    if args.stage == "prepare":
        if args.start_new or args.stop_after is not None:
            parser.error("--start-new and --stop-after apply only to training.")
        output_dir = working_dir / "fineweb_edu_gpt2_5b"
        command = [sys.executable, "-m", "data.prepare_fineweb", "--output-dir", str(output_dir),
                   "--session-hours", str(args.session_hours)]
        if not output_dir.exists():
            previous = sorted(input_dir.rglob("preparation.json"))
            if len(previous) > 1:
                raise ValueError("Attach only the MOST RECENT CPU preparation output.")
            if previous:
                command += ["--resume-from", str(previous[0].parent)]
    else:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != config.n_gpus:
            raise RuntimeError("Select GPU T4 x2 before running the training notebook.")
        data_dir = find_prepared_data(input_dir, config)
        output_dir = working_dir / "deepseek_250m_fineweb_5b_v1"
        checkpoint = find_checkpoint(input_dir, output_dir, args.start_new)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc_per_node=2", "train.py", "--config", "pretrain",
                   "--data-dir", str(data_dir), "--output-dir", str(output_dir),
                   "--session-hours", str(args.session_hours),
                   "--save-margin-minutes", str(args.save_margin_minutes)]
        if checkpoint is not None:
            command += ["--resume", str(checkpoint)]
        if args.stop_after is not None:
            command += ["--stop-after", str(args.stop_after)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
