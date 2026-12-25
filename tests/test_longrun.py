"""CPU checks: python -m unittest discover -s tests -v

Install requirements-data.txt as well as the training requirements.
Fixtures are deliberately tiny; these checks do not download FineWeb-Edu.
"""

import contextlib
import io
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from config.config import Config
from config.pretrain_config import PretrainConfig
from data import prepare_fineweb as prep
from kaggle_run import find_checkpoint, find_prepared_data
import train as trainer


def assert_same(test, a, b):
    if isinstance(a, torch.Tensor):
        test.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        test.assertEqual(a.keys(), b.keys())
        for key in a:
            assert_same(test, a[key], b[key])
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_same(test, x, y)
    else:
        test.assertEqual(a, b)


def small_config(root, name):
    config = Config()
    config.vocab_size, config.d = 32, 16
    config.n_layers, config.n_dense_layers = 2, 1
    config.max_seq_len, config.n_h, config.d_h, config.d_h_rope = 4, 2, 8, 4
    config.d_c, config.d_c_prime = 8, 8
    config.d_ff_moe, config.d_ff_dense, config.n_routed_experts = 8, 24, 8
    config.n_gpus, config.device, config.precision = 1, "cpu", "fp32"
    config.max_steps, config.warmup_steps, config.gradient_accumulation_steps = 7, 2, 3
    config.log_every, config.eval_every, config.save_every, config.eval_batches = 2, 3, 3, 7
    config.data_dir, config.output_dir = str(root / "data"), str(root / name)
    return config


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        data_dir = self.root / "data"
        (data_dir / "tokenizer").mkdir(parents=True)
        (data_dir / "tokenizer" / "fixture.txt").write_text("test fixture")
        for split, count in (("train", 69), ("validation", 29)):
            ((np.arange(count) * 7 + 3) % 32).astype("<u2").tofile(data_dir / f"{split}.bin")
        (data_dir / "metadata.json").write_text(json.dumps({
            "vocab_size": 32, "tokenizer_name": Config().tokenizer_name,
            "dtype": "<u2", "train_tokens": 69, "validation_tokens": 29,
        }))

    def run_train(self, config, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.train(config, **kwargs)

    def test_timed_stop_and_cross_directory_resume(self):
        self.run_train(small_config(self.root, "full"))
        config = small_config(self.root, "part1")
        # Three updates complete, then the collective deadline check requests stop.
        with patch.object(trainer, "session_limit_reached", side_effect=[False] * 3 + [True]):
            self.run_train(config, session_hours=1)
        checkpoint = self.root / "part1" / "latest.pt"
        middle = torch.load(checkpoint, weights_only=True)
        self.assertEqual(middle["step"], 3)
        self.assertEqual(middle["tokens_trained"], 36)
        self.run_train(small_config(self.root, "part2"), resume=checkpoint)
        full = torch.load(self.root / "full" / "latest.pt", weights_only=True)
        resumed = torch.load(self.root / "part2" / "latest.pt", weights_only=True)
        for key in ("model", "optimizer", "scaler", "step", "epoch", "batches_seen",
                    "skipped_updates", "best_validation_loss", "random_states", "tokens_trained"):
            assert_same(self, full[key], resumed[key])
        records = [json.loads(line) for line in (self.root / "part2" / "metrics.jsonl").read_text().splitlines()]
        self.assertTrue(any(r["event"] == "session_stop" and r["step"] == 3 for r in records))
        self.assertTrue((self.root / "part2" / "best_model.pt").is_file())

    def test_time_stop_at_zero_is_resumable(self):
        config = small_config(self.root, "zero")
        with patch.object(trainer, "session_limit_reached", return_value=True):
            self.run_train(config, session_hours=1)
        checkpoint = self.root / "zero" / "latest.pt"
        self.assertEqual(torch.load(checkpoint, weights_only=True)["step"], 0)
        self.run_train(config, resume=checkpoint, stop_after=1)
        self.assertEqual(torch.load(checkpoint, weights_only=True)["step"], 1)

    def test_other_rank_can_request_stop(self):
        # A local rank has time remaining, but MAX receives another rank's 1.
        with patch.object(trainer.time, "monotonic", return_value=0), \
             patch.object(trainer.dist, "is_initialized", return_value=True), \
             patch.object(trainer.dist, "all_reduce", side_effect=lambda t, op: t.fill_(1)):
            self.assertTrue(trainer.session_limit_reached(100, torch.device("cpu")))

    def test_invalid_session_budget(self):
        for hours, margin in ((0, 0), (1, 60), (float("nan"), 0), (1, -1)):
            with self.assertRaises(ValueError):
                self.run_train(small_config(self.root, "invalid"),
                               session_hours=hours, save_margin_minutes=margin)

    def test_pretrain_rejects_pilot_data(self):
        config = PretrainConfig()
        config.data_dir = str(self.root / "data")
        config.device, config.precision, config.n_gpus = "cpu", "fp32", 1
        with self.assertRaisesRegex(ValueError, "completed FineWeb"):
            self.run_train(config)

    def test_schedule_and_budget(self):
        config = PretrainConfig()
        self.assertEqual(config.max_steps, 305176)
        self.assertEqual(config.train_token_limit, 5_000_003_585)
        self.assertEqual(trainer.learning_rate_for_update(config, 2000), 3e-4)
        self.assertEqual(trainer.learning_rate_for_update(config, config.max_steps), 3e-5)
        self.assertGreater(trainer.learning_rate_for_update(config, 1001), 3e-5)
        self.assertEqual(config.model_arguments(), Config().model_arguments())


class FixtureTokenizer:
    eos_token_id = 0

    def __len__(self):
        return 64

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[1 + ord(char) % 63 for char in text] for text in texts]}

    def save_pretrained(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tokenizer.json").write_text('{"fixture": true}')


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sources = []
        for index in range(2):
            source = self.root / f"source{index}.parquet"
            texts = [f"Document {index}-{i}. Learning from different examples in our training fixture."
                     for i in range(100)]
            pq.write_table(pa.table({"text": texts}), source, row_group_size=10)
            self.sources.append(source)
        api = SimpleNamespace(
            dataset_info=lambda *a: SimpleNamespace(sha="a" * 40),
            model_info=lambda *a: SimpleNamespace(sha="b" * 40),
            list_repo_files=lambda *a, **kw: [f"sample/10BT/{i}.parquet" for i in range(2)],
        )
        def download(**kwargs):
            source = self.sources[int(Path(kwargs["filename"]).stem)]
            target = Path(kwargs["local_dir"]) / source.name
            shutil.copy2(source, target)
            return str(target)
        for patcher in (
            patch.object(prep, "HfApi", return_value=api),
            patch.object(prep, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **kw: FixtureTokenizer())),
            patch.object(prep, "hf_hub_download", side_effect=download),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def config(self, name):
        config = PretrainConfig()
        config.data_dir = str(self.root / name)
        config.vocab_size, config.max_seq_len = 64, 16
        config.train_token_limit, config.validation_token_limit = 4001, 1025
        config.validation_hash_modulus = 2
        return config

    def run_prepare(self, config, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return prep.prepare_fineweb(config, **kwargs)

    def test_interrupted_write_resumes_identically(self):
        self.assertTrue(self.run_prepare(self.config("full")))
        original_save = prep.save_progress
        calls = 0
        def crash_on_second_group(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated interruption before committing the cursor")
            return original_save(*args)
        with patch.object(prep, "save_progress", side_effect=crash_on_second_group):
            with self.assertRaises(OSError):
                self.run_prepare(self.config("partial"))
        self.assertFalse((self.root / "partial" / "metadata.json").exists())
        self.assertTrue(self.run_prepare(self.config("resumed"), resume_from=self.root / "partial"))
        for filename in ("train.bin", "validation.bin", "metadata.json"):
            self.assertEqual((self.root / "full" / filename).read_bytes(),
                             (self.root / "resumed" / filename).read_bytes())

    def test_time_pause_does_not_publish_incomplete_data(self):
        with patch.object(prep, "time", SimpleNamespace(monotonic=lambda: 0)):
            # Change time after initialization, before the first source download.
            with patch.object(prep.time, "monotonic", side_effect=[0, 40000]):
                self.assertFalse(self.run_prepare(self.config("paused"), session_hours=9))
        self.assertTrue((self.root / "paused" / "preparation.json").exists())
        self.assertFalse((self.root / "paused" / "metadata.json").exists())
        self.assertTrue(self.run_prepare(self.config("paused")))

    def test_normalized_copies_always_share_split(self):
        for index in range(100):
            self.assertEqual(prep.document_split(f"example {index} words", 2),
                             prep.document_split(f"  example\n{index}  words\t", 2))

    def test_incompatible_resume_and_short_file_rejected(self):
        config = self.config("data")
        self.run_prepare(config)
        config.train_token_limit += 1
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.run_prepare(config)
        config.train_token_limit -= 1
        (self.root / "data" / "train.bin").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "size is incorrect"):
            self.run_prepare(config)

    def test_source_exhaustion_is_an_error(self):
        config = self.config("too_large")
        config.train_token_limit = 10**9
        with self.assertRaisesRegex(RuntimeError, "Source exhausted"):
            self.run_prepare(config)
        self.assertFalse((Path(config.data_dir) / "metadata.json").exists())

    def test_notebook_discovery_and_resume_guards(self):
        config = self.config("input/data")
        self.run_prepare(config)
        inputs = self.root / "input"
        self.assertEqual(find_prepared_data(inputs, config), Path(config.data_dir))
        output = self.root / "output"
        self.assertIsNone(find_checkpoint(inputs, output, True))
        with self.assertRaises(ValueError):
            find_checkpoint(inputs, output, False)
        previous = inputs / "previous_run"
        previous.mkdir()
        (previous / "latest.pt").touch()
        self.assertEqual(find_checkpoint(inputs, output, False), previous / "latest.pt")
        with self.assertRaises(ValueError):
            find_checkpoint(inputs, output, True)


if __name__ == "__main__":
    unittest.main()
