"""CPU checks for the paper's training objective and evaluation metrics."""
import unittest
from unittest.mock import patch

import torch
import yaml

from src.baselines.pipeline.common import paper_metrics
from src.training import kdelta_fok_lora_mixed as kdelta
from src.training import op_sft_lora
from src.training.fgpo import _REPO_ROOT


class PaperTests(unittest.TestCase):
    def test_table5(self):
        with patch("sys.argv", ["train", "--model", "m", "--tokenized_path", "ds",
                               "--output_dir", "out", "--method_version", "test"]):
            op = op_sft_lora.parse_args()
        with patch("sys.argv", ["train", "--model", "m", "--knowledge_lora_root", "k",
                               "--data_root", "ds", "--output_dir", "out",
                               "--schedule", "base", "final", "--method_version", "test"]):
            kd = kdelta.parse_args()
        for args in (op, kd):
            self.assertEqual((args.lora_rank, args.lora_alpha, args.lora_dropout), (16, 32, 0))
            self.assertEqual(args.per_device_train_batch_size, 1)
        self.assertFalse(op.drop_correct)
        self.assertIsNone(op.lora_layers_to_transform)
        self.assertEqual((op.learning_rate, op.num_train_epochs), (2e-5, 1))
        self.assertEqual((kd.learning_rate, kd.epochs), (1e-4, 3))
        config = yaml.safe_load((_REPO_ROOT / "easyr1_patches/config.yaml").read_text())
        actor = config["worker"]["actor"]
        self.assertEqual(actor["model"]["lora"]["alpha"], 32)
        self.assertEqual(actor["optim"]["lr"], 1e-6)
        self.assertEqual(actor["optim"]["lr_scheduler_type"], "cosine")
        self.assertEqual(actor["optim"]["lr_warmup_ratio"], 0.03)

    def test_yes_no_normalization(self):
        logits = torch.zeros(3, 3, 5, requires_grad=True)
        with torch.no_grad():
            logits[:, :, 4] = 100  # An unrelated vocabulary token
            logits[:, 0, 2] = torch.log(torch.tensor(3.0))
        labels = torch.tensor([[-100, 2, -100], [-100, 2, -100], [-100, 1, -100]])
        loss = kdelta._loss(logits, labels, torch.tensor([1, 2]))
        expected = -torch.tensor([0.75, 0.75, 0.25]).log().mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(logits.grad[:, :, 4].count_nonzero().item(), 0)

    def test_ties_and_direction(self):
        for labels in ([0, 1], [1, 0]):
            result = paper_metrics([0.5, 0.5], labels)
            self.assertEqual(result["auroc"], 0.5)
            self.assertEqual(result["bias"], -0.5)
        self.assertEqual(paper_metrics([0.6, 0.6], [0, 1])["bias"], 0.5)
        self.assertIsNone(paper_metrics([0.3], [1])["auroc"])


if __name__ == "__main__":
    unittest.main()
