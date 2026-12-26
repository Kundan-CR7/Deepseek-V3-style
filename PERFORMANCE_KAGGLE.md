# Measure the training speed changes on T4 x2

The candidate keeps the 249,589,504 parameters, d=1024, sequence length 1024,
absorbed MLA equations, expert routing rule, and training configuration. There
is no MTP, FP8, token dropping, or change to the training data.

## What changed

1. `model/deepseek_moe.py` groups token/expert assignments once. Previously each
   expert called `torch.where` separately, requiring a CUDA synchronization.
   Now a stable sort groups assignments, a fixed-size scatter counts them, and
   one small counts transfer supplies the Python loop. All selected tokens are
   still processed; empty experts retain `grad=None`. In our configuration this
   reduces these token-selection synchronization points from 512 to 64 per GPU
   per optimizer update. Other synchronization points still exist.
2. `model/latent_attention_rope.py` uses explicit shared key/value head views
   with `expand`. Their head stride is zero, so these views do not copy the
   compressed keys and values. Equal query/key/value head counts may allow a
   fused attention backend that rejects implicit broadcasting. The benchmark
   reports the actual SDPA operators; it does not assume FlashAttention runs
   on T4. Downstream attention kernels can still allocate temporary tensors.

These are candidates until we measure the GPU result. CPU tests do not predict
T4 throughput. Mathematical equivalence does not promise a bitwise-identical
training trajectory after switching floating-point kernels.

## Preserve the current training run first

Let the current run stop cleanly and save `latest.pt`. For an interactive run,
Quick Save with output files included and verify the saved checkpoint exists
before ending the session. Run the benchmark when the training job has stopped;
two competing jobs would distort the timings and could exhaust GPU memory.

## Push the reviewed changes from the Mac

```bash
cd /Users/kundan/Deepseek
git add model/deepseek_moe.py model/latent_attention_rope.py benchmark_training.py tests/test_performance.py PERFORMANCE_KAGGLE.md
git commit -m "Reduce MoE dispatch synchronization and benchmark shared-head attention"
git push origin main
git rev-parse HEAD
```

## Run this single benchmark cell in Kaggle

Use T4 x2, Internet on, and attach `Deepseek-V3-dataset-5B`. Paste the full new
commit hash printed above into `CODE_REVISION`. This cell runs short comparisons;
it does not start a long training run or load/overwrite a training checkpoint.
The original code comes from commit 729a2fe in local Git history.

```python
from pathlib import Path
import json
import subprocess
import sys

CODE_REVISION = "PASTE_THE_NEW_FULL_COMMIT_HASH"
if len(CODE_REVISION) != 40 or any(c not in "0123456789abcdef" for c in CODE_REVISION):
    raise ValueError("Paste the full new commit hash printed on your Mac.")

project = Path("/kaggle/working/Deepseek-V3-style")
if not project.exists():
    subprocess.run([
        "git", "clone", "https://github.com/Kundan-CR7/Deepseek-V3-style.git", str(project)
    ], check=True)
subprocess.run(["git", "fetch", "origin", CODE_REVISION], cwd=project, check=True)
subprocess.run(["git", "checkout", "--detach", CODE_REVISION], cwd=project, check=True)
subprocess.run([
    sys.executable, "-m", "pip", "install", "--quiet", "-r", "requirements.txt"
], cwd=project, check=True)

reports = []
for variant in ("before", "after"):
    report = Path(f"/kaggle/working/speed_{variant}.json")
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc_per_node=2",
        "benchmark_training.py",
        "--variant", variant,
        "--warmup", "3",
        "--steps", "6",
        "--profile-attention",
        "--output", str(report),
    ], cwd=project, check=True)
    reports.append(json.loads(report.read_text()))

before, after = reports
for report in reports:
    print(
        report["variant"],
        f'{report["tokens_per_second"]:,.0f} tokens/s across both GPUs;',
        f'{report["peak_reserved_gib"]:.2f} GiB peak reserved on the busiest GPU',
    )
    print("Attention operators:", report["attention_operators"])

print(f'Speed ratio: {after["tokens_per_second"] / before["tokens_per_second"]:.2f}x')
```

Both comparisons use fresh weights initialized with the same seed, actual token
files, two DDP processes, FP16/scaling, AdamW, the balancing loss and router-bias
updates. The `after` run first checks CUDA FP16 module outputs and gradients
against the original implementation at the model's real feature widths. Timing
excludes initialization, warmup, the separate attention profile, validation and
checkpoint saves. It includes data loading and optimizer updates. This measures
short training-update performance, not guaranteed nine-hour throughput or quality.

If the candidate fails its CUDA checks or runs slower, retain the original
training revision. Do not delete a checkpoint or use `--start-new` to work around
a resume error. If the result is close/noisy, repeat the comparisons in reverse
order with a longer measured window before adopting the change.

## Optional next experiment: a larger microbatch

After comparing the implementations at batch size 1, run the candidate with
`--batch-size 2`. The benchmark uses 4 accumulation passes instead of 8:

```text
Current:   2 GPUs x 1 sequence  x 8 passes x 1024 tokens = 16,384 tokens/update
Candidate: 2 GPUs x 2 sequences x 4 passes x 1024 tokens = 16,384 tokens/update
```

This may improve GPU use, but can run out of memory. It is only a benchmark:
the current trainer deliberately rejects changed batch settings on resume.
Changing that training setting would require an explicit data-cursor migration
and validation; do not edit the live training config based only on this result.

## Resume after a successful same-batch benchmark

In the next training notebook, use the new reviewed code revision, the same
dataset, and the latest saved GPU output. Keep the original training config
(batch size 1, accumulation 8). Run:

```python
subprocess.run([
    sys.executable, "kaggle_run.py", "train", "--session-hours", "9"
], cwd=project, check=True)
```

There is no `--start-new`: the helper restores the existing weights, optimizer,
scaler, data cursor and successful-update number. The parameter keys/shapes and
saved configuration remain compatible. Numerical differences from kernel
selection and reduction order are expected.

## Verification

```bash
python -m unittest discover -s tests -v
```

The tests compare original/new outputs, input and parameter gradients, empty
experts, shared attention storage, causal behavior, the exact parameter count,
and continuation from an original training checkpoint. The existing data
preparation and timed-resume tests also run. The test dependencies include
`requirements-data.txt`; the GPU benchmark needs only `requirements.txt`.

Tiny CPU checks for the benchmark itself (these are not speed estimates):

```bash
python benchmark_training.py --variant before --cpu-check --warmup 1 --steps 2
python benchmark_training.py --variant after --cpu-check --warmup 1 --steps 2 --profile-attention
```
