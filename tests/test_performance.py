"""Formula, gradient and checkpoint checks for the training speed changes."""

from contextlib import ExitStack
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from benchmark_training import reference_classes, make_model
from config.pretrain_config import PretrainConfig
from model.deepseek_moe import DeepSeekMoE
from model.latent_attention_rope import LatentAttentionWithRope
import model.transformer_block as block_module
import test_longrun


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = Path(os.environ.get("DEEPSEEK_REFERENCE_REPO", ROOT))


class PerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.old_attention, cls.old_moe = reference_classes(REFERENCE_REPO)

    def compare_gradients(self, old, new):
        old_parameters = dict(old.named_parameters())
        new_parameters = dict(new.named_parameters())
        self.assertEqual(old_parameters.keys(), new_parameters.keys())
        for name, previous in old_parameters.items():
            current = new_parameters[name]
            self.assertEqual(previous.grad is None, current.grad is None, name)
            if previous.grad is not None:
                torch.testing.assert_close(previous.grad, current.grad,
                                           rtol=2e-5, atol=2e-6, msg=name)

    def test_moe_outputs_counts_and_all_gradients(self):
        for batch, length, top_k, shared in ((1, 1, 1, 0), (2, 7, 2, 1),
                                           (1, 5, 8, 2), (3, 4, 2, 0)):
            with self.subTest(batch=batch, length=length, top_k=top_k, shared=shared):
                torch.manual_seed(7)
                kwargs = dict(d=16, d_ff=12, n_routed_experts=8, top_k=top_k,
                              n_shared_experts=shared, route_scale=1.7)
                old, new = self.old_moe(**kwargs), DeepSeekMoE(**kwargs)
                new.load_state_dict(old.state_dict(), strict=True)
                x_old = torch.randn(batch, length, 16, requires_grad=True)
                x_new = x_old.detach().clone().requires_grad_()
                old_output, old_scores, old_counts = old(x_old)
                new_output, new_scores, new_counts = new(x_new)
                torch.testing.assert_close(old_output, new_output, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(old_scores, new_scores, rtol=0, atol=0)
                self.assertTrue(torch.equal(old_counts, new_counts))
                self.assertEqual(new_counts.sum().item(), batch * length * top_k)
                coefficients = torch.randn_like(old_output)
                ((old_output * coefficients).sum() + old_scores.square().sum()).backward()
                ((new_output * coefficients).sum() + new_scores.square().sum()).backward()
                torch.testing.assert_close(x_old.grad, x_new.grad, rtol=2e-5, atol=2e-6)
                self.compare_gradients(old, new)

    def test_unselected_experts_keep_none_gradients(self):
        torch.manual_seed(9)
        kwargs = dict(d=16, d_ff=12, n_routed_experts=8, top_k=2)
        old = self.old_moe(**kwargs)
        # Empty experts appear before, between, and after selected experts.
        old.router.expert_bias.copy_(torch.tensor([-10., 10., -10., -10., 10., -10., -10., -10.]))
        new = DeepSeekMoE(**kwargs)
        new.load_state_dict(old.state_dict())
        x = torch.randn(2, 6, 16)
        old_output, _, old_counts = old(x)
        new_output, _, new_counts = new(x)
        torch.testing.assert_close(old_output, new_output)
        self.assertEqual(new_counts.tolist(), [0, 12, 0, 0, 12, 0, 0, 0])
        self.assertTrue(torch.equal(old_counts, new_counts))
        old_output.square().sum().backward()
        new_output.square().sum().backward()
        self.compare_gradients(old, new)
        for expert_id in (0, 2, 3, 5, 6, 7):
            self.assertTrue(all(p.grad is None for p in new.routed_experts[expert_id].parameters()))

    def attention_pair(self):
        torch.manual_seed(11)
        kwargs = dict(d=32, d_c=16, d_c_prime=16, n_h=4, d_h=8,
                      d_h_rope=4, max_seq_len=16)
        old, new = self.old_attention(**kwargs), LatentAttentionWithRope(**kwargs)
        new.load_state_dict(old.state_dict(), strict=True)
        return old, new

    def test_attention_outputs_and_gradients(self):
        old, new = self.attention_pair()
        x_old = torch.randn(2, 9, 32, requires_grad=True)
        x_new = x_old.detach().clone().requires_grad_()
        old_output, new_output = old(x_old), new(x_new)
        torch.testing.assert_close(old_output, new_output, rtol=2e-5, atol=2e-6)
        coefficients = torch.randn_like(old_output)
        (old_output * coefficients).sum().backward()
        (new_output * coefficients).sum().backward()
        torch.testing.assert_close(x_old.grad, x_new.grad, rtol=2e-5, atol=2e-6)
        self.compare_gradients(old, new)

    def test_shared_views_and_causality(self):
        _, new = self.attention_pair()
        x = torch.randn(2, 9, 32)
        original_sdpa = torch.nn.functional.scaled_dot_product_attention
        observed = []

        def inspect(**kwargs):
            query, key, value = kwargs["query"], kwargs["key"], kwargs["value"]
            self.assertEqual(query.shape[1], key.shape[1])
            self.assertEqual(query.shape[1], value.shape[1])
            self.assertEqual(key.stride(1), 0)
            self.assertEqual(value.stride(1), 0)
            self.assertLess(key.untyped_storage().nbytes(), key.numel() * key.element_size())
            self.assertLess(value.untyped_storage().nbytes(), value.numel() * value.element_size())
            self.assertEqual(kwargs["scale"], new.scale)
            self.assertTrue(kwargs["is_causal"])
            observed.append(True)
            return original_sdpa(**kwargs)

        with patch("model.latent_attention_rope.F.scaled_dot_product_attention", side_effect=inspect):
            full = new(x)
        self.assertEqual(len(observed), 1)
        prefix = new(x[:, :4])
        torch.testing.assert_close(full[:, :4], prefix, rtol=2e-5, atol=2e-6)

    def test_full_model_and_parameter_count(self):
        config = PretrainConfig()
        with torch.device("meta"):
            old = make_model(config, "before", REFERENCE_REPO)
            new = make_model(config, "after", REFERENCE_REPO)
        self.assertEqual(sum(p.numel() for p in new.parameters()), 249_589_504)
        self.assertEqual({k: v.shape for k, v in old.state_dict().items()},
                         {k: v.shape for k, v in new.state_dict().items()})

    def test_old_training_checkpoint_resumes_with_new_modules(self):
        fixture = test_longrun.TrainingTests("test_timed_stop_and_cross_directory_resume")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        with ExitStack() as stack:
            stack.enter_context(patch.object(block_module, "LatentAttentionWithRope", self.old_attention))
            stack.enter_context(patch.object(block_module, "DeepSeekMoE", self.old_moe))
            fixture.run_train(test_longrun.small_config(fixture.root, "old_full"), stop_after=3)
            fixture.run_train(test_longrun.small_config(fixture.root, "old_part"), stop_after=2)
        fixture.run_train(test_longrun.small_config(fixture.root, "new_resume"),
                          resume=fixture.root / "old_part" / "latest.pt", stop_after=3)
        old = torch.load(fixture.root / "old_full" / "latest.pt", weights_only=True)
        new = torch.load(fixture.root / "new_resume" / "latest.pt", weights_only=True)
        for key in ("step", "epoch", "batches_seen", "tokens_trained"):
            self.assertEqual(old[key], new[key])
        for key, value in old["model"].items():
            torch.testing.assert_close(value, new["model"][key], rtol=2e-5, atol=2e-6, msg=key)
        self.assertEqual(old["optimizer"]["param_groups"], new["optimizer"]["param_groups"])
        for index, state in old["optimizer"]["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(value, new["optimizer"]["state"][index][name],
                                           rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
