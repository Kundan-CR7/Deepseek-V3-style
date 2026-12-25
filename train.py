import argparse
import json
import math
import os
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from config.config import Config
from config.pretrain_config import PretrainConfig
from data.token_dataset import TokenDataset
from model.deepseek_model import DeepSeekModel
from model.language_model_loss import LanguageModelLoss
from model.moe_balance_loss import MoEBalanceLoss


def learning_rate_for_update(config, update):
    """update is 1-based: warm up, then follow a cosine to the minimum LR."""
    if config.warmup_steps > 0 and update <= config.warmup_steps:
        return config.learning_rate * update / config.warmup_steps

    if config.warmup_steps == 0:
        progress = (update - 1) / max(1, config.max_steps - 1)
    else:
        progress = (update - config.warmup_steps) / (
            config.max_steps - config.warmup_steps
        )
    return config.min_learning_rate + 0.5 * (
        config.learning_rate - config.min_learning_rate
    ) * (1.0 + math.cos(math.pi * progress))


def make_train_loader(config, dataset, sampler, batches_seen, device):
    """Continue this rank's shuffled epoch from its saved batch position."""
    # The sampler already shuffled and divided the indices between GPUs.
    indices = list(sampler)[batches_seen * config.batch_size :]
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=indices,
        drop_last=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        # Keep DataLoader bookkeeping independent of the model's random state.
        generator=torch.Generator().manual_seed(config.seed + sampler.epoch),
    )


@torch.no_grad()
def evaluate(model, loader, loss_function, device, use_fp16):
    """Mean next-token loss over a fixed, nonduplicated validation subset."""
    was_training = model.training
    model.eval()
    totals = torch.zeros(2, device=device, dtype=torch.float64)

    for input_ids, target_ids in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        target_ids = target_ids.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_fp16):
            logits, _, _ = model(input_ids)
            loss = loss_function(logits, target_ids)
        # Sum token losses before dividing by the GLOBAL number of tokens.
        totals[0] += loss.double() * target_ids.numel()
        totals[1] += target_ids.numel()

    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    result = (totals[0] / totals[1]).item()
    model.train(was_training)
    if not math.isfinite(result):
        raise FloatingPointError("Validation loss is not finite.")
    return result


def atomic_save(state, path):
    """Replace a checkpoint only after the new file has finished writing."""
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def session_limit_reached(deadline, device):
    """All ranks stop together if ANY rank reaches the session deadline."""
    stop = torch.tensor(int(time.monotonic() >= deadline), device=device)
    if dist.is_initialized():
        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
    return bool(stop.item())


def train(config, resume=None, stop_after=None, session_hours=None, save_margin_minutes=20.0):
    session_started = time.monotonic()
    deadline = None
    if session_hours is not None:
        if not math.isfinite(session_hours) or not math.isfinite(save_margin_minutes):
            raise ValueError("Session hours and save margin must be finite.")
        if session_hours <= 0 or not 0 <= save_margin_minutes < session_hours * 60:
            raise ValueError("Require positive session hours and a smaller nonnegative save margin.")
        # Budget includes model/data setup. Reserve time for the final save.
        deadline = session_started + session_hours * 3600 - save_margin_minutes * 60
    # torchrun supplies these process numbers. One process controls one GPU.
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != config.n_gpus:
        raise ValueError("Launch one process per configured GPU with torchrun.")
    if config.device not in ("cuda", "cpu"):
        raise ValueError("This trainer supports CUDA, or CPU checks with FP32.")
    if config.precision not in ("fp16", "fp32"):
        raise ValueError("precision must be fp16 or fp32.")
    if config.device == "cpu" and config.precision != "fp32":
        raise ValueError("Use precision='fp32' for a CPU check.")
    if min(config.batch_size, config.gradient_accumulation_steps,
           config.max_steps, config.log_every, config.eval_every,
           config.eval_batches, config.save_every) <= 0:
        raise ValueError("Batch sizes, update counts, and intervals must be positive.")
    if not 0 <= config.warmup_steps < config.max_steps:
        raise ValueError("Require 0 <= warmup_steps < max_steps.")
    if not 0 <= config.min_learning_rate <= config.learning_rate:
        raise ValueError("Require 0 <= min_learning_rate <= learning_rate.")
    if stop_after is not None and stop_after <= 0:
        raise ValueError("stop_after must be positive.")

    if config.device == "cuda":
        if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
            raise RuntimeError("The requested CUDA GPU is not available.")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")

    try:
        use_fp16 = config.precision == "fp16"
        output_dir = Path(config.output_dir)
        data_dir = Path(config.data_dir)
        data_metadata = json.loads((data_dir / "metadata.json").read_text())
        if hasattr(config, "training_token_budget"):
            expected_data = {
                "dataset_name": config.dataset_name,
                "dataset_config": config.dataset_config,
                "train_tokens": config.train_token_limit,
                "validation_tokens": config.validation_token_limit,
            }
            if any(data_metadata.get(key) != value for key, value in expected_data.items()):
                raise ValueError("Pretraining requires the completed FineWeb-Edu token files for this budget.")
        if resume is None and (output_dir / "latest.pt").exists():
            raise FileExistsError("Use --resume for this run, or choose a new output_dir.")

        train_dataset = TokenDataset(config, "train")
        validation_dataset = TokenDataset(config, "validation")
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank,
            shuffle=True, seed=config.seed, drop_last=True,
        )
        if len(train_sampler) < config.batch_size:
            raise ValueError("There is not enough training data for one batch per GPU.")

        # A fixed prefix, partitioned without padding or duplicate examples.
        validation_count = min(
            len(validation_dataset),
            config.eval_batches * config.batch_size * world_size,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=config.batch_size,
            sampler=range(rank, validation_count, world_size),
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(config.seed),
        )

        torch.manual_seed(config.seed)
        model = DeepSeekModel(**config.model_arguments()).to(device)
        # Decay matrices; leave the one-dimensional RMSNorm scales undecayed.
        optimizer = torch.optim.AdamW(
            [
                {"params": [p for p in model.parameters() if p.ndim >= 2],
                 "weight_decay": config.weight_decay},
                {"params": [p for p in model.parameters() if p.ndim < 2],
                 "weight_decay": 0.0},
            ],
            lr=config.learning_rate,
            betas=config.betas,
            fused=device.type == "cuda",
        )
        scaler = torch.amp.GradScaler(device.type, enabled=use_fp16)
        lm_loss_function = LanguageModelLoss()
        balance_loss_function = MoEBalanceLoss(config.top_k, config.balance_alpha)
        routers = [block.feed_forward_layer.router
                   for block in model.blocks if block.use_moe]

        step, epoch, batches_seen, skipped_updates = 0, 0, 0, 0
        best_validation_loss = math.inf
        resume_random_state = None
        if resume is not None:
            checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
            old_config, new_config = checkpoint["config"].copy(), vars(config).copy()
            # Relocating files or changing reporting intervals is safe.
            for name in ("data_dir", "output_dir", "log_every", "eval_every",
                         "save_every"):
                old_config.pop(name, None)
                new_config.pop(name, None)
            if old_config != new_config or checkpoint["data_metadata"] != data_metadata:
                raise ValueError("Resume requires the same training settings and prepared data.")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
            step, epoch = checkpoint["step"], checkpoint["epoch"]
            batches_seen = checkpoint["batches_seen"]
            skipped_updates = checkpoint["skipped_updates"]
            best_validation_loss = checkpoint["best_validation_loss"]
            resume_random_state = checkpoint["random_states"][rank]
            del checkpoint

        # Unselected experts may have no gradient in a particular batch.
        training_model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=True,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        ) if world_size > 1 else model

        train_sampler.set_epoch(epoch)
        if not 0 <= batches_seen <= len(train_sampler) // config.batch_size:
            raise ValueError("Checkpoint batch position is outside this epoch.")
        train_iterator = iter(make_train_loader(
            config, train_dataset, train_sampler, batches_seen, device
        ))
        torch.manual_seed(config.seed + rank)
        if resume_random_state is not None:
            torch.set_rng_state(resume_random_state["cpu"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(resume_random_state["cuda"], device)

        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "config.json").write_text(json.dumps(vars(config), indent=2))
            (output_dir / "data_metadata.json").write_text(json.dumps(data_metadata, indent=2))
            shutil.copytree(data_dir / "tokenizer", output_dir / "tokenizer", dirs_exist_ok=True)
            print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}; "
                  f"processes: {world_size}; fixed validation examples: {validation_count}", flush=True)

        tokens_per_update = (
            world_size * config.batch_size * config.gradient_accumulation_steps * config.max_seq_len
        )
        metrics_path = output_dir / "metrics.jsonl"
        if rank == 0 and resume is not None:
            # Carry the previous history and best weights into this session's
            # output, even if validation does not improve during this session.
            for name in ("metrics.jsonl", "best_model.pt"):
                previous_file = Path(resume).parent / name
                current_file = output_dir / name
                if previous_file.is_file() and not current_file.exists():
                    shutil.copy2(previous_file, current_file)

        def write_metrics(record):
            if rank == 0:
                with metrics_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, allow_nan=False) + "\n")

        def save_checkpoint(save_best=False, validation_loss=None):
            # Periodic saves and timed stops preserve exactly the same state.
            random_state = {"cpu": torch.get_rng_state(), "cuda": None}
            if device.type == "cuda":
                random_state["cuda"] = torch.cuda.get_rng_state(device)
            random_states = [None] * world_size
            if world_size > 1:
                dist.all_gather_object(random_states, random_state)
            else:
                random_states[0] = random_state
            if rank == 0:
                atomic_save({
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "config": vars(config),
                    "data_metadata": data_metadata, "step": step, "epoch": epoch,
                    "batches_seen": batches_seen, "skipped_updates": skipped_updates,
                    "best_validation_loss": best_validation_loss, "random_states": random_states,
                    "tokens_trained": step * tokens_per_update,
                }, output_dir / "latest.pt")
                if save_best:
                    atomic_save({
                        "model": model.state_dict(), "model_arguments": config.model_arguments(),
                        "step": step, "validation_loss": validation_loss,
                    }, output_dir / "best_model.pt")
            if world_size > 1:
                dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

        stopped_for_time = False
        run_until = min(config.max_steps, stop_after or config.max_steps)
        training_model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        last_log_time, last_log_step = time.perf_counter(), step
        consecutive_skips = 0
        while step < run_until:
            # Check at an update boundary; never abandon accumulated gradients.
            if deadline is not None and session_limit_reached(deadline, device):
                stopped_for_time = True
                break
            optimizer.zero_grad(set_to_none=True)
            learning_rate = learning_rate_for_update(config, step + 1)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            losses = torch.zeros(2, device=device, dtype=torch.float64)
            expert_counts = torch.zeros(
                (len(routers), config.n_routed_experts), device=device, dtype=torch.int64
            )
            for accumulation_index in range(config.gradient_accumulation_steps):
                try:
                    input_ids, target_ids = next(train_iterator)
                except StopIteration:
                    epoch += 1
                    batches_seen = 0
                    # New epoch -> new permutation, reproducible from seed + epoch.
                    train_sampler.set_epoch(epoch)
                    train_iterator = iter(make_train_loader(
                        config, train_dataset, train_sampler, batches_seen, device
                    ))
                    input_ids, target_ids = next(train_iterator)
                batches_seen += 1
                input_ids = input_ids.to(device, non_blocking=True)
                target_ids = target_ids.to(device, non_blocking=True)

                # Synchronize gradients only on the last accumulation pass.
                synchronize = accumulation_index == config.gradient_accumulation_steps - 1
                context = training_model.no_sync() if world_size > 1 and not synchronize else nullcontext()
                with context:
                    with torch.autocast(device_type=device.type, dtype=torch.float16,
                                        enabled=use_fp16):
                        logits, affinity_scores, layer_counts = training_model(input_ids)
                        lm_loss = lm_loss_function(logits, target_ids)
                        balance_loss = sum(
                            (balance_loss_function(s) for s in affinity_scores if s is not None),
                            torch.zeros((), device=device),
                        )
                        # L = L_LM + sum_l L_balance,l; alpha is already included.
                        total_loss = lm_loss + balance_loss
                    if not torch.isfinite(total_loss):
                        raise FloatingPointError("Training loss is not finite.")
                    # Dividing by A averages gradients over A equal-size batches.
                    scaler.scale(total_loss / config.gradient_accumulation_steps).backward()

                losses += torch.stack((lm_loss.detach(), balance_loss.detach())).double() / config.gradient_accumulation_steps
                if routers:
                    expert_counts += torch.stack([c for c in layer_counts if c is not None])

            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip, error_if_nonfinite=not use_fp16
            )
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < previous_scale:
                # Overflow: no optimizer update, LR advance, or expert-bias update.
                skipped_updates += 1
                consecutive_skips += 1
                if rank == 0:
                    print(f"Skipped overflowing update; gradient scale={scaler.get_scale()}", flush=True)
                if consecutive_skips >= 20:
                    raise FloatingPointError("Twenty consecutive updates overflowed.")
                continue

            consecutive_skips = 0
            step += 1
            if world_size > 1 and routers:
                dist.all_reduce(expert_counts, op=dist.ReduceOp.SUM)
            for index, router in enumerate(routers):
                router.update_expert_bias(expert_counts[index], config.bias_update_speed)

            if step % config.log_every == 0 or step == run_until:
                if world_size > 1:
                    dist.all_reduce(losses, op=dist.ReduceOp.SUM)
                    losses /= world_size
                lm_value, balance_value = losses.tolist()
                elapsed = time.perf_counter() - last_log_time
                tokens_per_second = (step - last_log_step) * (
                    world_size * config.batch_size * config.gradient_accumulation_steps * config.max_seq_len
                ) / max(elapsed, 1e-9)
                memory_message = ""
                peak_reserved_gib = None
                if device.type == "cuda":
                    # Largest PyTorch-reserved peak among the GPUs in this run.
                    peak_memory = torch.tensor(
                        torch.cuda.max_memory_reserved(device) / 1024**3, device=device
                    )
                    if world_size > 1:
                        dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX)
                    peak_reserved_gib = peak_memory.item()
                    memory_message = f" peak_reserved_gib={peak_reserved_gib:.2f}"
                if rank == 0:
                    print(f"step={step} epoch={epoch} tokens={step * tokens_per_update} lm={lm_value:.4f} "
                          f"balance={balance_value:.6f} lr={learning_rate:.3g} "
                          f"grad_norm={gradient_norm.item():.3f} tokens/s={tokens_per_second:.0f}"
                          f"{memory_message}", flush=True)
                write_metrics({
                    "event": "train", "step": step, "epoch": epoch,
                    "tokens_trained": step * tokens_per_update,
                    "lm": lm_value, "balance": balance_value, "lr": learning_rate,
                    "grad_norm_before_clip": gradient_norm.item(),
                    "tokens_per_second": tokens_per_second,
                    "peak_reserved_gib": peak_reserved_gib,
                    # Global counts per MoE layer, for this successful update.
                    "expert_counts": expert_counts.cpu().tolist() if rank == 0 else [],
                })
                last_log_time, last_log_step = time.perf_counter(), step

            improved = False
            validation_loss = None
            if step % config.eval_every == 0 or step == run_until:
                # Use the unwrapped model: ranks may have different val batch counts.
                validation_loss = evaluate(model, validation_loader, lm_loss_function, device, use_fp16)
                improved = validation_loss < best_validation_loss
                best_validation_loss = min(best_validation_loss, validation_loss)
                write_metrics({"event": "validation", "step": step,
                               "tokens_trained": step * tokens_per_update,
                               "lm": validation_loss})
                if rank == 0:
                    print(f"validation step={step} lm={validation_loss:.4f}", flush=True)

            if step % config.save_every == 0 or step == run_until or improved:
                save_checkpoint(save_best=improved, validation_loss=validation_loss)

        if stopped_for_time:
            # Also saves the cursor/RNG if an FP16 overflow consumed a batch
            # without advancing the successful-update counter.
            save_checkpoint()
            write_metrics({"event": "session_stop", "step": step,
                           "tokens_trained": step * tokens_per_update})
            if rank == 0:
                print("Session time budget reached; full checkpoint saved.", flush=True)

        if rank == 0:
            print(f"Stopped at successful update {step}. Latest checkpoint: {output_dir / 'latest.pt'}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("pilot", "pretrain"), default="pilot",
                        help="Keep the original TinyStories pilot or select the new 5B-token run.")
    parser.add_argument("--data-dir", help="Prepared data folder; may be read-only Kaggle input.")
    parser.add_argument("--output-dir", help="Writable run folder for checkpoints and metrics.")
    parser.add_argument("--session-hours", type=float,
                        help="Total session budget in hours, including the final save margin.")
    parser.add_argument("--save-margin-minutes", type=float, default=20.0,
                        help="Reserve this much of the session budget for saving; default 20.")
    parser.add_argument("--resume", help="Path to a full latest.pt training checkpoint.")
    parser.add_argument("--stop-after", type=int,
                        help="Stop at this total successful-update count; keep the configured LR schedule.")
    arguments = parser.parse_args()
    config = PretrainConfig() if arguments.config == "pretrain" else Config()
    if arguments.data_dir:
        config.data_dir = arguments.data_dir
    if arguments.output_dir:
        config.output_dir = arguments.output_dir
    train(config, resume=arguments.resume, stop_after=arguments.stop_after,
          session_hours=arguments.session_hours, save_margin_minutes=arguments.save_margin_minutes)
