# Training the 249.59M model on about 5 billion tokens

The model architecture is unchanged: `d=1024`, context length 1024, nine
transformer blocks, MLA and MoE, and no multi-token prediction. This is a new
FineWeb-Edu pretraining run. Keep the TinyStories pilot checkpoint separately.

## What changed, and why

| File | Purpose |
|---|---|
| `config/pretrain_config.py` | The full-run data and learning-rate settings. |
| `data/prepare_fineweb.py` | CPU preparation with document-level validation separation and restart support. |
| `train.py` | A session time budget, persistent metrics, and the same full checkpoint on every stop. |
| `kaggle_run.py` | Finds attached Kaggle data/checkpoints and launches the appropriate process. |
| `tests/test_longrun.py` | Small offline checks for interrupted preparation and exact CPU training resume. |

The original `Config()` remains the TinyStories pilot. Select the full run with
`train.py --config pretrain`; the Kaggle helper does this automatically.

## The numbers

Each successful optimizer update processes:

```text
2 GPUs × 1 sequence/GPU × 8 accumulation passes × 1024 tokens = 16,384 tokens
ceil(5,000,000,000 / 16,384) = 305,176 successful updates
305,176 × 16,384 = 5,000,003,584 training-token presentations
```

Preparation stores 5,000,003,585 training tokens: one extra is needed for the
final next-token target. It also stores 1,048,577 validation tokens. Their binary
files occupy about 10 GB in total. Overflowed FP16 updates can consume additional
data without increasing the successful-update count.

The learning rate warms up for 2,000 updates to `3e-4`, then follows one cosine
decay to `3e-5` at update 305,176. These are initial training settings to evaluate,
not a claim of optimal hyperparameters. Session restarts do not restart warmup.

The source is [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).
The preparer records exact dataset and tokenizer revisions. A hash of each
document's normalized text assigns about 0.1% of documents to validation. Exact
normalized copies get the same split, even when encountered in different files.
This does not remove near-duplicates or guarantee benchmark decontamination.
GPT-2 tokenization happens after splitting; EOS separates documents. Training
windows can span an EOS boundary, as in the pilot's packed-token format.

## 1. Push the updated code from your Mac

From `/Users/kundan/Deepseek`, review `git diff`, then commit and push these files:

```bash
git add .gitignore requirements-data.txt train.py config/pretrain_config.py data/prepare_fineweb.py kaggle_run.py TRAINING_KAGGLE.md tests/test_longrun.py
git commit -m "Add resumable FineWeb-Edu pretraining and timed Kaggle sessions"
git push origin main
git rev-parse HEAD
```

Copy the full commit printed by the last command. It pins the notebook to the
code you reviewed, rather than silently changing code during later sessions.
Prepared tokens and checkpoints remain excluded from Git.

## 2. Prepare the data in a CPU notebook

Create a NEW Kaggle Python notebook. Set **Accelerator: None**, **Internet: On**.
Do not attach the TinyStories dataset or the old pilot notebook. Preparation
uses CPU; the GPU quota is for training.

Paste this first cell. Replace only the commit placeholder:

```python
import os
from pathlib import Path
import subprocess
import sys

CODE_REVISION = "PASTE_YOUR_FULL_COMMIT_HASH_HERE"
if len(CODE_REVISION) != 40 or any(c not in "0123456789abcdef" for c in CODE_REVISION):
    raise ValueError("Paste the full commit printed by git rev-parse HEAD.")

project = Path("/kaggle/working/Deepseek-V3-style")
if not project.exists():
    subprocess.run([
        "git", "clone", "https://github.com/Kundan-CR7/Deepseek-V3-style.git", str(project)
    ], check=True)
os.chdir(project)
subprocess.run(["git", "fetch", "origin", CODE_REVISION], check=True)
subprocess.run(["git", "checkout", "--detach", CODE_REVISION], check=True)
print("Using code:", CODE_REVISION)
```

Second cell:

```python
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-data.txt"], check=True)
subprocess.run([sys.executable, "kaggle_run.py", "prepare", "--session-hours", "9"], check=True)
```

Choose **Save Version → Save & Run All**. This starts a separate clean session;
the notebook's cells must work from top to bottom. Once the background run is
started you can close the browser. See [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks).

Preparation checkpoints after each source row group. If interrupted halfway
through a row group, the next run discards its uncommitted token bytes and redoes
that group. Only one raw Parquet file is downloaded at a time into temporary
storage, so the entire raw corpus is not retained. A resumed session may
redownload the current source file, but already committed groups are not
retokenized. The time budget is checked between row groups/downloads; allow
margin for a download or group already in progress.

Two possible normal results:

- **`COMPLETE`**: the output folder has `metadata.json`; both token budgets were
  met, and the data can be used for training.
- **`Preparation paused safely`**: preserve the output folder containing
  `preparation.json`, both `.bin` files and `tokenizer/`. Create the next CPU
  notebook, attach ONLY this most recent preparation output through **Add
  Input**, and run the same two cells. The helper copies it to writable storage
  and continues. A normal pause is a successful notebook run, not a failed job.

Changing the data settings during preparation is rejected. Tokenization-library
versions are recorded and checked on resume. If the script reports a version
mismatch, install the exact versions it names before resuming.

For local CPU preparation instead (requires about 10 GB final storage plus a
roughly 2 GB source file and temporary overhead):

```bash
python -m pip install -r requirements-data.txt
python -m data.prepare_fineweb --session-hours 9
```

Repeating that command resumes in place. Never run two preparers on one folder.

## 3. Check the new run on the two T4 GPUs

After CPU preparation says `COMPLETE`, create a new GPU notebook. Select **T4
x2**, turn Internet on for the GitHub clone, and attach the completed CPU
notebook output. Use the same first cell above. Do not attach the TinyStories
checkpoint: the full run starts with newly initialized weights.

Run these checks INTERACTIVELY, one cell at a time:

```python
subprocess.run([
    sys.executable, "kaggle_run.py", "train", "--start-new", "--stop-after", "10"
], check=True)
```

```python
subprocess.run([
    sys.executable, "kaggle_run.py", "train", "--stop-after", "12"
], check=True)
```

The second command performs only updates 11 and 12. These use the FULL
305,176-update schedule. Expected learning rates are `1.5e-6` at update 10 and
`1.8e-6` at update 12 because warmup is now 2,000 updates.

The default training session budget is nine hours including a 20-minute save
reserve. To exercise the elapsed-time stop interactively after the resume check:

```python
subprocess.run([
    sys.executable, "kaggle_run.py", "train",
    "--session-hours", "0.1", "--save-margin-minutes", "2",
], check=True)
```

This requests roughly four minutes of training/setup followed by a checkpoint
save. Both ranks must exit with `Session time budget reached; full checkpoint
saved.` Short local CPU tests cannot replace this real GPU check.

## 4. Start the background training session

Preserve the interactive checks' output first: use **Quick Save** with the
option to save output files. Verify that the saved version's Output contains
`deepseek_250m_fineweb_5b_v1/latest.pt`. Saving notebook text alone is insufficient.

Create the background GPU notebook and attach:

1. The completed CPU preparation output.
2. The saved GPU output with the latest FULL checkpoint.

Use the same GitHub setup cell and ONLY this training cell:

```python
subprocess.run([
    sys.executable, "kaggle_run.py", "train", "--session-hours", "9"
], check=True)
```

Choose **Save Version → Save & Run All**. Remove the old 10/12-update test cells
from this notebook so they are not rerun. The helper requires a checkpoint for
resume and refuses to silently initialize a new model if you forgot to attach
one. Stop the unused interactive GPU session once its outputs are safely saved;
do not leave both interactive and background GPU sessions using quota.

Nine hours includes a 20-minute reserve: the trainer requests a coordinated stop
at an update boundary after about 8 hours 40 minutes. It saves full state and
exits normally. The margin is precautionary, not protection against every
platform interruption. Periodic checkpoints are still saved every 500 updates.
Reduce the session budget if your remaining GPU quota is smaller.

For the NEXT background session, attach the latest saved GPU notebook output
instead of the old one. Keep the same data input and code revision. Run the same
training cell. The helper restores the optimizer, gradient scaler, global step,
data cursor, RNG states and router biases. It carries forward `metrics.jsonl`
and the previous `best_model.pt` even if validation does not improve this session.

Read-only token files stay under `/kaggle/input`, so GPU output contains model
checkpoints and logs rather than another 10 GB copy of the dataset.

## What to monitor

- Every 20 updates: LM loss, balancing loss, learning rate, gradient norm before
  clipping, global tokens/second, and the maximum per-GPU PyTorch-reserved peak.
- Every 1,000 updates: loss on the same 256 held-out sequences (262,144 tokens).
- Every 500 updates and every timed stop: full `latest.pt` for resuming.
- Whenever validation improves: `best_model.pt` for inference.
- `metrics.jsonl`: persistent training/validation records and global per-expert
  assignment counts. Only evaluated checkpoints compete for “best”. Timed stops
  save without an extra validation pass, to leave time for writing outputs.

At the measured pilot speed, 5B tokens requires about 240–253 training hours,
before validation, saving and setup. This is a planning estimate, not a promised
runtime or language-quality result. Review held-out loss, generated text and
expert usage during the run; pretraining is followed by evaluation and later
instruction fine-tuning.

## Local verification

```bash
python -m unittest discover -s tests -v
```

The tests cover interrupted binary writes, exact resumed token output, document
split consistency, incomplete-data rejection, timed CPU training stops, full
resume state equality, global schedule arithmetic and notebook input guards.
They use tiny fixtures and do not download the full corpus or exercise CUDA.
