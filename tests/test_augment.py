import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from src.datasets.gait_dataset_v2 import SeqDataset
from src.models.cnn_lstm_v2 import CNNLSTM
from src.training.augment import (
    AUG_CHOICES,
    _random_affine,
    _random_coat_morph,
    _random_erasing,
    _random_hflip,
    augment_gait_batch,
)
from src.training.sam import SAM, disable_running_stats, enable_running_stats


def _make_dummy_silhouette(B, T=None, H=64, W=64, device="cpu"):
    """Tao silhouette gia lap giong nguoi (x in [20..44], y in [4..60]) de test."""
    base = torch.zeros(B, 1, H, W, device=device, dtype=torch.float32)
    base[:, :, 4:14, 27:37] = 1.0    # dau
    base[:, :, 14:40, 22:42] = 1.0   # than
    base[:, :, 40:60, 24:30] = 1.0   # chan trai
    base[:, :, 40:60, 34:40] = 1.0   # chan phai
    # Them chi tiet bat doi xung de kiem tra flip
    base[:, :, 18:28, 22:26] = 0.5
    if T is not None:
        return base.unsqueeze(1).expand(B, T, 1, H, W).clone()
    return base


class TestGaitAugmentation(unittest.TestCase):
    def test_modes_4d_and_5d_shape_range_cpu(self):
        torch.manual_seed(42)
        for mode in AUG_CHOICES:
            x4 = _make_dummy_silhouette(8)
            y4 = augment_gait_batch(x4, mode)
            self.assertEqual(y4.shape, x4.shape)
            self.assertEqual(y4.dtype, x4.dtype)
            self.assertGreaterEqual(float(y4.min()), 0.0)
            self.assertLessEqual(float(y4.max()), 1.0)
            if mode == "none":
                self.assertTrue(torch.equal(y4, x4))

            x5 = _make_dummy_silhouette(4, T=12)
            y5 = augment_gait_batch(x5, mode)
            self.assertEqual(y5.shape, x5.shape)
            self.assertEqual(y5.dtype, x5.dtype)
            self.assertGreaterEqual(float(y5.min()), 0.0)
            self.assertLessEqual(float(y5.max()), 1.0)
            if mode == "none":
                self.assertTrue(torch.equal(y5, x5))

    def test_invalid_mode_raises(self):
        x4 = _make_dummy_silhouette(2)
        with self.assertRaises(ValueError):
            augment_gait_batch(x4, "unknown_mode")

    def test_clip_consistency_across_T_frames(self):
        """Moi phep augment phai nhat quan tuyet doi qua toan bo T frame cua tung clip."""
        torch.manual_seed(123)
        x5 = _make_dummy_silhouette(8, T=16)
        for mode in ("base", "flip", "coat", "full"):
            out = augment_gait_batch(x5, mode)
            for t in range(1, out.size(1)):
                self.assertTrue(
                    torch.allclose(out[:, 0], out[:, t], atol=1e-6),
                    f"Clip khong nhat quan tai frame {t} voi mode={mode}",
                )

    def test_individual_ops_behavior(self):
        torch.manual_seed(7)
        x5 = _make_dummy_silhouette(16, T=4)

        flipped = _random_hflip(x5, p=1.0)
        self.assertTrue(torch.equal(flipped, torch.flip(x5, dims=[-1])))

        warped = _random_affine(x5, p=1.0)
        self.assertFalse(torch.allclose(warped, x5))

        dilated = _random_coat_morph(x5, p_dil=1.0, p_ero=0.0)
        # Dilation chi tang hoac giu nguyen gia tri pixel -> tong pixel phai lon hon
        self.assertGreater(float(dilated.sum()), float(x5.sum()))

        eroded = _random_coat_morph(x5, p_dil=0.0, p_ero=1.0)
        # Erosion chi giam hoac giu nguyen gia tri pixel -> tong pixel phai nho hon
        self.assertLess(float(eroded.sum()), float(x5.sum()))

        erased = _random_erasing(x5, p=1.0)
        self.assertLess(float(erased.sum()), float(x5.sum()))

    def test_seq_dataset_temporal_jitter_bounds(self):
        """Kiem tra SeqDataset._pick voi aug_temporal=True cho moi do dai video."""
        np.random.seed(99)
        lengths = [1, 5, 23, 24, 29, 30, 50, 120, 204]
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = os.path.join(tmp, "dummy.csv")
            pd.DataFrame({
                "subj_dir": ["001"] * len(lengths),
                "angle_dir": ["090"] * len(lengths),
                "start": [0] * len(lengths),
                "length": lengths,
                "label": [0] * len(lengths),
            }).to_csv(csv_p, index=False)

            ds = SeqDataset(csv_p, frames_path="unused.npy", T=30, train=True, aug_temporal=True)
            saw_resampled = False
            for L in lengths:
                for _ in range(25):
                    rel = ds._pick(L)
                    if isinstance(rel, slice):
                        idx = np.arange(rel.start, rel.stop)
                    else:
                        idx = rel
                        if L >= 24 and (idx[-1] - idx[0] + 1) != 30:
                            saw_resampled = True
                    self.assertEqual(len(idx), 30)
                    self.assertGreaterEqual(int(idx.min()), 0)
                    self.assertLess(int(idx.max()), L)
            self.assertTrue(saw_resampled, "aug_temporal=True phai sinh ra it nhat 1 lan thay doi toc do")

    @unittest.skipUnless(torch.cuda.is_available(), "Can GPU CUDA")
    def test_cuda_amp_lstm_asam_step(self):
        """Dam bao augment + CNNLSTM + ASAM 2 buoc + AMP chay on dinh tren GPU (dung co che guard nhu train_v2)."""
        torch.manual_seed(1)
        device = torch.device("cuda")
        model = CNNLSTM(num_classes=8, temporal="lstm", feat_dim=64, dropout=0.2).to(device)
        optimizer = SAM(model.parameters(), torch.optim.AdamW, rho=0.5, adaptive=True, lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        x = _make_dummy_silhouette(4, T=10, device=device)
        y = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.long)

        completed_steps = 0
        for _ in range(6):
            x_aug = augment_gait_batch(x, "full")
            self.assertEqual(x_aug.device.type, "cuda")
            self.assertTrue(torch.isfinite(x_aug).all().item())

            enable_running_stats(model)
            with torch.amp.autocast("cuda", enabled=True):
                logits1 = model(x_aug)
                loss1 = torch.nn.functional.cross_entropy(logits1.float(), y)
            scaler.scale(loss1).backward()
            scaler.unscale_(optimizer)
            if not torch.isfinite(optimizer._grad_norm()):
                optimizer.zero_grad()
                scaler.update()
                continue
            optimizer.first_step(zero_grad=True)
            scaler.update()

            disable_running_stats(model)
            with torch.amp.autocast("cuda", enabled=True):
                logits2 = model(x_aug)
                loss2 = torch.nn.functional.cross_entropy(logits2.float(), y)
            scaler.scale(loss2).backward()
            scaler.unscale_(optimizer)
            if not torch.isfinite(optimizer._grad_norm()):
                for pg in optimizer.param_groups:
                    for p in pg["params"]:
                        if "old_p" in optimizer.state[p]:
                            p.data.copy_(optimizer.state[p]["old_p"])
                optimizer.zero_grad()
                scaler.update()
                continue
            optimizer.second_step(zero_grad=True)
            scaler.update()

            self.assertTrue(torch.isfinite(loss1).item())
            self.assertTrue(torch.isfinite(loss2).item())
            completed_steps += 1

        self.assertGreaterEqual(completed_steps, 2)
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p).all().item())


if __name__ == "__main__":
    unittest.main()
