"""Unit tests verifying mathematical equivalence and safety of speed optimizations."""
import copy
import gc
import time
import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.evaluation.openset_utils_v2 import rank1_openset, rank1_pairwise_openset
from src.models.cnn_model_attention import CBAMBlock, ChannelAttention, SpatialAttention
from src.models.deepgait_p3d_v2 import DeepGaitP3D, P3DResBlock
from src.models.fast_gait_v2 import DeepGaitL2HPP, DeepGaitMHPP, FastGLHPP, _FastP3DBlock, _P3DResBlock
from src.models.resnet_hpp_v2 import HPPPartHead
from src.training.cautious import CautiousAdamW
from src.training.sam import SAM, disable_running_stats, enable_running_stats
from src.training.sophia import SophiaG


def _set_fast_p3d(mod, enabled):
    count = 0
    for m in mod.modules():
        if hasattr(m, "fast_p3d"):
            m.fast_p3d = bool(enabled)
            count += 1
    return count


def _compare_pair(mod_ref, x_ref, tol=1e-4, rtol=1e-5, train_mode=True, seed=1234):
    """So sanh forward, backward gradients, va BN running stats giua fast_p3d=False va True."""
    mod_fast = copy.deepcopy(mod_ref)
    assert _set_fast_p3d(mod_ref, False) > 0
    assert _set_fast_p3d(mod_fast, True) > 0

    mod_ref.train(train_mode)
    mod_fast.train(train_mode)

    x1 = x_ref.clone().detach().requires_grad_(True)
    x2 = x_ref.clone().detach().requires_grad_(True)

    torch.manual_seed(seed)
    y1 = mod_ref(x1)
    torch.manual_seed(seed)
    y2 = mod_fast(x2)

    assert torch.allclose(y1, y2, atol=tol, rtol=rtol), (
        f"Forward max_abs_diff={(y1 - y2).abs().max().item():.3e} (atol={tol:.1e}, rtol={rtol:.1e})"
    )

    if train_mode:
        grad_out = torch.randn_like(y1)
        (y1 * grad_out).sum().backward()
        (y2 * grad_out).sum().backward()

        assert torch.allclose(x1.grad, x2.grad, atol=tol, rtol=rtol), (
            f"Input grad max_abs_diff={(x1.grad - x2.grad).abs().max().item():.3e}"
        )

        for (n1, p1), (n2, p2) in zip(mod_ref.named_parameters(), mod_fast.named_parameters()):
            assert n1 == n2
            assert (p1.grad is None) == (p2.grad is None), f"Grad None mismatch at {n1}"
            if p1.grad is not None:
                assert torch.allclose(p1.grad, p2.grad, atol=tol, rtol=rtol), (
                    f"Param grad mismatch at {n1}: abs={(p1.grad - p2.grad).abs().max().item():.3e}, "
                    f"pmax={p1.grad.abs().max().item():.3e}"
                )

    sd1 = mod_ref.state_dict()
    sd2 = mod_fast.state_dict()
    assert list(sd1.keys()) == list(sd2.keys()), "state_dict keys mismatch"
    max_buf_diff = 0.0
    for k in sd1:
        assert sd1[k].shape == sd2[k].shape, f"Shape mismatch at {k}"
        if sd1[k].is_floating_point():
            d = (sd1[k] - sd2[k]).abs().max().item()
            if d > max_buf_diff:
                max_buf_diff = d
        else:
            assert torch.equal(sd1[k], sd2[k]), f"Non-float buffer mismatch at {k}"
    assert max_buf_diff < tol, f"Buffer/state max_abs_diff={max_buf_diff:.3e} >= {tol:.1e}"


class TestSpeedOptimizations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        np.random.seed(0)

    def test_cbam_and_hpp_pooling_equivalence(self):
        ca = ChannelAttention(64, reduction=8)
        x1 = torch.randn(4, 64, 16, 16, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)

        y_new = ca(x1)
        avg_ref = ca.mlp(ca.avg_pool(x2).view(4, 64))
        max_ref = ca.mlp(ca.max_pool(x2).view(4, 64))
        y_ref = x2 * ca.sigmoid(avg_ref + max_ref).view(4, 64, 1, 1)

        self.assertLess((y_new - y_ref).abs().max().item(), 1e-6)
        g = torch.randn_like(y_new)
        (y_new * g).sum().backward()
        (y_ref * g).sum().backward()
        self.assertLess((x1.grad - x2.grad).abs().max().item(), 1e-6)

        sa = SpatialAttention(kernel_size=7)
        x3 = torch.randn(4, 64, 16, 16, requires_grad=True)
        x4 = x3.detach().clone().requires_grad_(True)
        y_sa_new = sa(x3)
        avg_sa = torch.mean(x4, dim=1, keepdim=True)
        max_sa, _ = torch.max(x4, dim=1, keepdim=True)
        y_sa_ref = x4 * sa.sigmoid(sa.conv(torch.cat([avg_sa, max_sa], dim=1)))
        self.assertLess((y_sa_new - y_sa_ref).abs().max().item(), 1e-6)

        cbam = CBAMBlock(64, reduction=8)
        xc = torch.randn(2, 64, 16, 16)
        self.assertEqual(cbam(xc).shape, xc.shape)

        hpp = HPPPartHead(32, num_parts=16, out_dim=128)
        xh1 = torch.randn(3, 32, 16, 12, requires_grad=True)
        xh2 = xh1.detach().clone().requires_grad_(True)
        yh1 = hpp(xh1)
        f_max = xh2.max(dim=-1).values
        f_avg = xh2.mean(dim=-1)
        yh2 = torch.einsum("bpc,pcd->bpd", (f_max + f_avg).transpose(1, 2), hpp.part_fc).reshape(3, 128)
        self.assertLess((yh1 - yh2).abs().max().item(), 1e-6)

    def test_p3d_blocks_equivalence_fp32(self):
        cases = [
            ("P3DResBlock_s1_id", P3DResBlock(16, 16, stride=1), (2, 16, 8, 8, 8)),
            ("P3DResBlock_s2_sc", P3DResBlock(16, 24, stride=2), (2, 16, 8, 12, 12)),
            ("_FastP3DBlock_s1", _FastP3DBlock(16, 16, spatial_stride=1, groups=4), (2, 16, 8, 8, 8)),
            ("_FastP3DBlock_s2", _FastP3DBlock(16, 24, spatial_stride=2, groups=4), (2, 16, 8, 12, 12)),
            ("_P3DResBlock_s1_id", _P3DResBlock(16, 16, spatial_stride=1, groups=4, drop_path=0.0), (2, 16, 8, 8, 8)),
            ("_P3DResBlock_s2_sc", _P3DResBlock(16, 24, spatial_stride=2, groups=4, drop_path=0.0), (2, 16, 8, 12, 12)),
            ("_P3DResBlock_droppath", _P3DResBlock(16, 24, spatial_stride=1, groups=4, drop_path=0.2), (4, 16, 6, 8, 8)),
        ]
        for name, blk, shape in cases:
            with self.subTest(block=name):
                x = torch.randn(*shape)
                _compare_pair(copy.deepcopy(blk), x, tol=1e-4, train_mode=True, seed=99)
                _compare_pair(copy.deepcopy(blk), x, tol=1e-4, train_mode=False, seed=99)

    def test_full_models_and_checkpoint_interop(self):
        x = torch.randn(2, 6, 1, 64, 64)
        model_builders = [
            ("DeepGaitM", lambda: DeepGaitMHPP(num_classes=8, feat_dim=256, drop_path_rate=0.1)),
            ("DeepGaitL2_nockpt", lambda: DeepGaitL2HPP(num_classes=8, feat_dim=256, drop_path_rate=0.1, grad_ckpt=False)),
            ("DeepGaitL2_ckpt", lambda: DeepGaitL2HPP(num_classes=8, feat_dim=256, drop_path_rate=0.1, grad_ckpt=True)),
            ("FastGLHPP", lambda: FastGLHPP(num_classes=8, feat_dim=256)),
            ("DeepGaitP3D", lambda: DeepGaitP3D(num_classes=8, feat_dim=256)),
        ]
        for name, fn in model_builders:
            with self.subTest(model=name):
                m_ref = fn()
                _compare_pair(m_ref, x, tol=1e-4, train_mode=True, seed=42)
                _compare_pair(copy.deepcopy(m_ref), x, tol=1e-4, train_mode=False, seed=42)

                # Test loading state_dict across fast_p3d=False <-> True
                m_other = fn()
                _set_fast_p3d(m_ref, False)
                _set_fast_p3d(m_other, True)
                m_other.load_state_dict(m_ref.state_dict(), strict=True)
                m_ref.eval()
                m_other.eval()
                with torch.no_grad():
                    self.assertLess((m_ref.embed(x) - m_other.embed(x)).abs().max().item(), 1e-4)

    def test_sam_cautious_sophia_set_to_none_and_bn_freeze(self):
        model = DeepGaitMHPP(num_classes=4, feat_dim=128)
        _set_fast_p3d(model, True)
        x = torch.randn(2, 4, 1, 64, 64)
        y = torch.tensor([0, 1])

        opt = SAM(model.parameters(), torch.optim.AdamW, lr=1e-3, rho=0.5, adaptive=True)
        model.train()
        enable_running_stats(model)
        loss1 = F.cross_entropy(model(x), y)
        loss1.backward()
        opt.first_step(zero_grad=True)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

        bn_stats_before = {
            k: v.clone()
            for k, v in model.state_dict().items()
            if k.endswith("running_mean") or k.endswith("running_var")
        }
        disable_running_stats(model)
        loss2 = F.cross_entropy(model(x), y)
        loss2.backward()
        opt.second_step(zero_grad=True)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        bn_stats_after = model.state_dict()
        for k, v_before in bn_stats_before.items():
            self.assertTrue(torch.equal(v_before, bn_stats_after[k]), f"BN stat changed during SAM step 2: {k}")

        # Verify CautiousAdamW and SophiaG handle p.grad is None cleanly
        opt_c = CautiousAdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        opt_c.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        opt_c.step()
        opt_c.zero_grad(set_to_none=True)
        opt_c.step()  # all grads None

        opt_s = SophiaG(model.parameters(), lr=1e-3, rho=0.02, ef_weight=1.0)
        opt_s.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        opt_s.update_hessian()
        opt_s.step(bs=2)
        opt_s.zero_grad(set_to_none=True)
        opt_s.step(bs=2)  # all grads None

    def test_openset_gpu_vs_cpu_equivalence(self):
        rng = np.random.default_rng(7)
        angles = [0, 18, 36, 54, 72]
        g_rows, p_rows = [], []
        for s in range(60):
            for a in angles:
                g_rows.append({"subject": s, "angle": a, "cond": "nm"})
                for c in ("nm", "bg", "cl"):
                    p_rows.append({"subject": s, "angle": a, "cond": c})
        g_df = pd.DataFrame(g_rows)
        p_df = pd.DataFrame(p_rows)
        g_emb = rng.standard_normal((len(g_df), 64)).astype(np.float32)
        p_emb = rng.standard_normal((len(p_df), 64)).astype(np.float32)
        pen = rng.uniform(0.0, 0.4, size=len(g_df)).astype(np.float32)

        for use_pen in (False, True):
            hp = pen if use_pen else None
            c1, a1 = rank1_openset(g_df, g_emb, p_df, p_emb, hubness_pen=hp, hub_alpha=0.5, use_gpu=False)
            c2, a2 = rank1_openset(g_df, g_emb, p_df, p_emb, hubness_pen=hp, hub_alpha=0.5, use_gpu=True, chunk_size=17)
            for k in c1:
                self.assertAlmostEqual(c1[k], c2[k], places=5)
            self.assertEqual(a1.keys(), a2.keys())

            pw1, pa1 = rank1_pairwise_openset(g_df, g_emb, p_df, p_emb, hubness_pen=hp, hub_alpha=0.5, use_gpu=False)
            pw2, pa2 = rank1_pairwise_openset(g_df, g_emb, p_df, p_emb, hubness_pen=hp, hub_alpha=0.5, use_gpu=True, chunk_size=17)
            for k in pw1:
                self.assertAlmostEqual(pw1[k], pw2[k], places=5)
            self.assertEqual(pa1.keys(), pa2.keys())


if __name__ == "__main__":
    unittest.main()
