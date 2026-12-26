"""Compare training implementations without loading or saving a training checkpoint.

Kaggle: torchrun --standalone --nproc_per_node=2 benchmark_training.py --variant before
        torchrun --standalone --nproc_per_node=2 benchmark_training.py --variant after
Run these after the training session has stopped and its outputs are preserved.
"""

import argparse
import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import time
import types
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset

from config.pretrain_config import PretrainConfig
from data.token_dataset import TokenDataset
from kaggle_run import find_prepared_data
from model.deepseek_model import DeepSeekModel
from model.language_model_loss import LanguageModelLoss
from model.moe_balance_loss import MoEBalanceLoss
from model.deepseek_moe import DeepSeekMoE
from model.latent_attention_rope import LatentAttentionWithRope
import model.transformer_block as block_module
from train import learning_rate_for_update


REFERENCE_COMMIT = "729a2feb0b9041721b0b184bfa45e57fa5862ece"


def reference_classes(repo, revision=REFERENCE_COMMIT):
    """Read the two original modules from our committed, local Git history."""
    classes = []
    for filename, class_name in (
        ("latent_attention_rope.py", "LatentAttentionWithRope"),
        ("deepseek_moe.py", "DeepSeekMoE"),
    ):
        source = subprocess.check_output(
            ["git", "show", f"{revision}:model/{filename}"], cwd=repo, text=True
        )
        module = types.ModuleType(f"model._reference_{filename[:-3]}")
        module.__package__ = "model"
        exec(compile(source, f"{revision}:model/{filename}", "exec"), module.__dict__)
        classes.append(getattr(module, class_name))
    return tuple(classes)


def make_model(config, variant, reference_repo):
    if variant == "after":
        return DeepSeekModel(**config.model_arguments())
    attention, moe = reference_classes(reference_repo)
    with patch.object(block_module, "LatentAttentionWithRope", attention), \
            patch.object(block_module, "DeepSeekMoE", moe):
        return DeepSeekModel(**config.model_arguments())


def verify_cuda_modules(config, device, reference_repo):
    """Check FP16 outputs and gradients at the real model widths before timing.

The short sequence keeps this check cheap. Fused attention can round differently
from the math backend; compare with FP16 tolerances rather than bitwise equality.
"""
    old_attention, old_moe = reference_classes(reference_repo)
    attention_args = {name: getattr(config, name) for name in
                      ("d", "d_c", "d_c_prime", "n_h", "d_h", "d_h_rope", "max_seq_len")}
    moe_args = dict(d=config.d, d_ff=config.d_ff_moe, n_routed_experts=config.n_routed_experts,
                    top_k=config.top_k, n_shared_experts=config.n_shared_experts,
                    route_scale=config.route_scale)
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(123)
        for old_class, new_class, kwargs in ((old_attention, LatentAttentionWithRope, attention_args),
                                             (old_moe, DeepSeekMoE, moe_args)):
            old, new = old_class(**kwargs).to(device), new_class(**kwargs).to(device)
            new.load_state_dict(old.state_dict(), strict=True)
            old_x = torch.randn(1, min(64, config.max_seq_len), config.d, device=device, requires_grad=True)
            new_x = old_x.detach().clone().requires_grad_()
            with torch.autocast("cuda", dtype=torch.float16):
                old_result, new_result = old(old_x), new(new_x)
            if isinstance(old_result, tuple):
                torch.testing.assert_close(old_result[1], new_result[1], rtol=0, atol=0)
                torch.testing.assert_close(old_result[2], new_result[2], rtol=0, atol=0)
                old_result, new_result = old_result[0], new_result[0]
            torch.testing.assert_close(old_result, new_result, rtol=0.02, atol=0.002)
            coefficients = torch.randn_like(old_result, dtype=torch.float32)
            (old_result.float() * coefficients).sum().backward()
            (new_result.float() * coefficients).sum().backward()
            torch.testing.assert_close(old_x.grad, new_x.grad, rtol=0.04, atol=0.005)
            for (old_name, old_p), (new_name, new_p) in zip(old.named_parameters(), new.named_parameters()):
                if old_name != new_name or (old_p.grad is None) != (new_p.grad is None):
                    raise AssertionError("Parameter names or unused-expert gradients changed.")
                if old_p.grad is not None:
                    torch.testing.assert_close(old_p.grad, new_p.grad, rtol=0.04, atol=0.005, msg=old_name)


def profile_attention(model, config, device):
    """Identify the actual SDPA operator, outside the timed benchmark."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    # A separate layer avoids invoking backward hooks on a DDP-managed layer
    # outside a DDP forward. Its weights are never used for continued training.
    attention_layer = copy.deepcopy(model.blocks[0].attention_layer)
    attention_layer.zero_grad(set_to_none=True)
    x = torch.randn(config.batch_size, config.max_seq_len, config.d, device=device)
    with torch.profiler.profile(activities=activities) as profile:
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            output = attention_layer(x)
            loss = output.float().square().mean()
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return sorted({event.key for event in profile.key_averages()
                   if "scaled_dot_product" in event.key or "efficient_attention" in event.key
                   or "flash_attention" in event.key})


def run(args):
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    config = PretrainConfig()
    if args.cpu_check:
        if world_size != 1:
            raise ValueError("The tiny CPU check uses one process.")
        torch.set_num_threads(1)
        config.vocab_size, config.d = 32, 16
        config.n_layers, config.n_dense_layers = 2, 1
        config.max_seq_len, config.n_h, config.d_h, config.d_h_rope = 4, 2, 8, 4
        config.d_c, config.d_c_prime = 8, 8
        config.d_ff_moe, config.d_ff_dense = 8, 24
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available() or world_size != 2 or torch.cuda.device_count() != 2:
            raise RuntimeError("Run with torchrun --standalone --nproc_per_node=2 on T4 x2.")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group("nccl")

    try:
        # Compare batch sizes without changing the number of tokens per update.
        config.batch_size = args.batch_size
        config.gradient_accumulation_steps = 8 // args.batch_size
        if args.variant == "after" and device.type == "cuda":
            verify_cuda_modules(config, device, args.reference_repo)
            torch.cuda.empty_cache()
            if rank == 0:
                print("CUDA FP16 module output/gradient checks passed.", flush=True)
        accumulation = config.gradient_accumulation_steps
        token_count = world_size * config.batch_size * accumulation * config.max_seq_len
        max_attempts = args.warmup + args.steps + 40  # allow initial FP16 scale adjustment
        sample_count = max_attempts * accumulation * config.batch_size
        generator = torch.Generator().manual_seed(config.seed + rank)
        if args.cpu_check:
            tokens = torch.randint(config.vocab_size, (sample_count, config.max_seq_len + 1),
                                   generator=generator)
            dataset = TensorDataset(tokens[:, :-1], tokens[:, 1:])
            indices = range(sample_count)
        else:
            config.data_dir = str(Path(args.data_dir) if args.data_dir else
                                  find_prepared_data(Path("/kaggle/input"), config))
            dataset = TokenDataset(config, "train")
            indices = torch.randint(len(dataset), (sample_count,), generator=generator).tolist()
        iterator = iter(DataLoader(dataset, batch_size=config.batch_size, sampler=indices,
                                   num_workers=0, pin_memory=device.type == "cuda",
                                   generator=generator))
        torch.manual_seed(config.seed)
        model = make_model(config, args.variant, args.reference_repo).to(device)
        optimizer = torch.optim.AdamW(
            [{"params": [p for p in model.parameters() if p.ndim >= 2],
              "weight_decay": config.weight_decay},
             {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
            lr=config.learning_rate, betas=config.betas, fused=device.type == "cuda",
        )
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        training_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True,
                             broadcast_buffers=False, gradient_as_bucket_view=True) \
            if world_size > 1 else model
        lm_loss_function = LanguageModelLoss()
        balance_loss_function = MoEBalanceLoss(config.top_k, config.balance_alpha)
        routers = [block.feed_forward_layer.router for block in model.blocks if block.use_moe]
        successful, skipped = 0, 0
        measured_seconds, measured_updates, measured_skips = 0.0, 0, 0
        if rank == 0:
            print(f"Benchmark {args.variant}: {sum(p.numel() for p in model.parameters()):,} "
                  f"parameters; batch/GPU={config.batch_size}; accumulation={accumulation}; "
                  f"tokens/update={token_count:,}. No training checkpoints will be written.", flush=True)
        for attempt in range(max_attempts):
            measuring = successful >= args.warmup
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                if successful == args.warmup and measured_updates == 0 and measured_skips == 0:
                    torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_for_update(config, successful + 1)
            counts = torch.zeros((len(routers), config.n_routed_experts), device=device, dtype=torch.int64)
            for microbatch in range(accumulation):
                input_ids, target_ids = next(iterator)
                input_ids = input_ids.to(device, non_blocking=True)
                target_ids = target_ids.to(device, non_blocking=True)
                context = training_model.no_sync() if world_size > 1 and microbatch < accumulation - 1 \
                    else nullcontext()
                with context:
                    with torch.autocast(device_type=device.type, dtype=torch.float16,
                                        enabled=device.type == "cuda"):
                        logits, scores, layer_counts = training_model(input_ids)
                        loss = lm_loss_function(logits, target_ids) + sum(
                            (balance_loss_function(s) for s in scores if s is not None),
                            torch.zeros((), device=device))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Benchmark loss is not finite.")
                    scaler.scale(loss / accumulation).backward()
                counts += torch.stack([c for c in layer_counts if c is not None])
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip,
                                           error_if_nonfinite=device.type == "cpu")
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            overflow = scaler.get_scale() < old_scale
            if not overflow:
                if world_size > 1:
                    dist.all_reduce(counts)
                for index, router in enumerate(routers):
                    router.update_expert_bias(counts[index], config.bias_update_speed)
                successful += 1
            else:
                skipped += 1
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
            if world_size > 1:
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if measuring:
                measured_seconds += elapsed.item()
                measured_updates += int(not overflow)
                measured_skips += int(overflow)
            if measured_updates >= args.steps:
                break
        if measured_updates < args.steps:
            raise RuntimeError("Too many overflowing benchmark updates; inspect training stability.")
        peak = torch.tensor(torch.cuda.max_memory_reserved(device) / 1024**3
                            if device.type == "cuda" else 0.0, device=device)
        if world_size > 1:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        result = {
            "variant": args.variant, "batch_per_gpu": config.batch_size, "accumulation": accumulation,
            "world_size": world_size, "sequence_length": config.max_seq_len,
            "tokens_per_update": token_count, "measured_updates": measured_updates,
            "seconds": measured_seconds, "tokens_per_second": token_count * measured_updates / measured_seconds,
            "peak_reserved_gib": peak.item(), "skipped_updates": skipped,
            "measured_skipped_updates": measured_skips, "torch_version": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU CHECK ONLY",
            "data": config.data_dir if not args.cpu_check else "tiny synthetic check",
            "cuda_equivalence_checked": args.variant == "after" and device.type == "cuda",
        }
        if args.profile_attention:
            result["attention_operators"] = profile_attention(model, config, device)
        if rank == 0:
            print(json.dumps(result, indent=2), flush=True)
            if args.output:
                path = Path(args.output)
                if path.suffix != ".json":
                    raise ValueError("Benchmark output must be a .json file, never a checkpoint.")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("before", "after"), required=True)
    parser.add_argument("--reference-repo", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--data-dir", help="Default: locate the attached FineWeb-Edu dataset.")
    parser.add_argument("--output", help="Optional small JSON report; no model weights are saved.")
    parser.add_argument("--profile-attention", action="store_true")
    parser.add_argument("--cpu-check", action="store_true", help="Tiny offline functionality check only.")
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 1:
        parser.error("warmup and steps must both be positive")
    run(args)


if __name__ == "__main__":
    main()
