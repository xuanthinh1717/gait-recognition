import types
import torch
import torch.nn as nn

from src.datasets.gait_dataset_v2 import GEIDataset, SeqDataset
from src.evaluation.openset_utils_v2 import (
    apply_postproc, build_model, extract_embeddings, fit_train_hubness,
    fit_train_postproc, rank1_openset, rank1_pairwise_openset, should_tta_flip,
)
from src.training.augment import augment_gait_batch
from src.training.cautious import CautiousAdamW
from src.training.sam import SAM, disable_running_stats, enable_running_stats
from src.training.sophia import SophiaG
from src.training.train_v2 import (
    CanonicalNMAligner, PKSampler, QualityMarginTracker, SWADAccumulator,
    ViewAwareXBM, arcface_logits, batch_all_triplet_loss,
    batch_hard_triplet_loss, compute_batch_loss, compute_koleo_loss,
    compute_metric_loss, compute_metric_loss_parts, compute_opl_loss,
    compute_rkd_loss, compute_rtm_loss, grad_reverse, recompute_bn_stats,
)


def test_all_models_forward_backward():
    specs = [
        ("gei", (4, 1, 64, 64), 1024),
        ("mean", (4, 8, 1, 64, 64), 256),
        ("lstm", (4, 8, 1, 64, 64), 256),
        ("geihpp", (4, 1, 64, 64), 1024),
        ("meanhpp", (4, 8, 1, 64, 64), 1024),
        ("bilstmhpp", (4, 8, 1, 64, 64), 1024),
        ("geipart", (4, 1, 64, 64), 1024),
        ("gaitbase", (4, 8, 1, 64, 64), 1024),
        ("deepgaitp3d", (4, 8, 1, 64, 64), 1024),
        ("fastset", (4, 8, 1, 64, 64), 1024),
        ("fastmt", (4, 8, 1, 64, 64), 1024),
        ("fastbilstm", (4, 8, 1, 64, 64), 1024),
        ("fastpartattn", (4, 8, 1, 64, 64), 1024),
        ("fastgl", (4, 8, 1, 64, 64), 1024),
        ("fastres", (4, 8, 1, 64, 64), 1024),
        ("fastmtpart", (4, 8, 1, 64, 64), 1024),
        ("fastresmt", (4, 8, 1, 64, 64), 1024),
        ("fastresmtdy", (4, 8, 1, 64, 64), 1024),
        ("deepgaitl2", (4, 8, 1, 64, 64), 1024),
        ("deepgaitl2part", (4, 8, 1, 64, 64), 2048),
        ("deepgaitl3", (4, 8, 1, 64, 64), 1024),
        ("fastresmtpart", (4, 8, 1, 64, 64), 2048),
    ]
    for name, shape, fd in specs:
        m = build_model(name, num_classes=16, feat_dim=fd)
        x = torch.rand(*shape)
        logits, emb = m(x, return_embed=True)
        assert logits.shape == (4, 16)
        assert emb.shape == (4, fd)
        if hasattr(m, "forward_parts"):
            # Verify per-part L2 normalization (16 parts each unit norm -> total norm sqrt(16) = 4.0)
            norms = emb.view(4, 16, fd // 16).norm(dim=-1)
            assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
        (logits.sum() + emb.sum()).backward()


def test_part_wise_losses_and_batch_all():
    m = build_model("geipart", num_classes=8, feat_dim=256)
    x = torch.rand(8, 1, 64, 64)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    ba = batch_all_triplet_loss(torch.randn(8, 64), y, margin=0.2)
    assert ba.ndim == 0 and ba.item() >= 0.0

    args = types.SimpleNamespace(
        incremental_loss=False, label_smoothing=0.1, arcface=True, arcface_s=30.0,
        arcface_m=0.35, arcface_k=1, switch_arcface_acc=75.0, arcface_warmup=10.0,
        arcface_weight=0.25, triplet_weight=1.0, triplet_margin=0.2, metric_loss="triplet_all",
    )
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    loss, out, emb = compute_batch_loss(m, x, y, crit, args, active_arcface=True, cur_m=0.2)
    assert out.shape == (8, 8)
    assert emb.shape == (8, 256)
    loss.backward()


def test_fastmtpart_cross_view_part_loss():
    m = build_model("fastmtpart", num_classes=8, feat_dim=256)
    x = torch.rand(8, 6, 1, 64, 64)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    ang = torch.tensor([0, 90, 0, 90, 0, 90, 0, 90])
    args = types.SimpleNamespace(
        incremental_loss=False, label_smoothing=0.1, arcface=True, arcface_s=30.0,
        arcface_m=0.35, arcface_k=1, switch_arcface_acc=75.0, arcface_warmup=8.0,
        arcface_weight=0.20, triplet_weight=1.0, triplet_margin=0.2, metric_loss="triplet",
        cross_view_triplet=True, same_view_neg_weight=0.5,
    )
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    loss, out, emb = compute_batch_loss(m, x, y, crit, args, active_arcface=True, cur_m=0.2, ang=ang)
    assert out.shape == (8, 8) and emb.shape == (8, 256)
    loss.backward()


def test_coatpart_and_fullpart_aug():
    x4 = torch.ones(6, 1, 64, 64)
    x5 = torch.ones(4, 8, 1, 64, 64)
    for mode in ("coatpart", "fullpart"):
        y4 = augment_gait_batch(x4, mode)
        y5 = augment_gait_batch(x5, mode)
        assert y4.shape == x4.shape and y5.shape == x5.shape
        assert 0.0 <= float(y5.min()) <= float(y5.max()) <= 1.0


def test_sam_samsophia_rng_sync_and_lstm_contiguous():
    torch.manual_seed(42)
    for m_name in ("bilstmhpp", "fastbilstm"):
        m = build_model(m_name, num_classes=8, dropout=0.3, feat_dim=256)
        opt = SAM(m.parameters(), SophiaG, rho=0.05, adaptive=False, base_rho=0.02, lr=1e-3, ef_weight=1.0)
        x = torch.rand(4, 6, 1, 64, 64)
        y = torch.tensor([0, 1, 2, 3])
        crit = nn.CrossEntropyLoss()

        m.train()
        cpu_rng = torch.get_rng_state()
        enable_running_stats(m)
        loss1 = m(x, return_embed=True)[0]
        crit(loss1, y).backward()
        opt.first_step(zero_grad=True)

        # Confirm second step works cleanly with restored RNG state and contiguous LSTM weights
        torch.set_rng_state(cpu_rng)
        disable_running_stats(m)
        loss2 = crit(m(x), y)
        loss2.backward()
        opt.second_step(zero_grad=True, bs=4)
        for p in m.bilstm.parameters():
            assert p.is_contiguous()


def test_pk_balanced_covers_all_conditions():
    # 12 identities, each has 6 nm + 2 bg + 2 cl = 10 samples (like CASIA-B ratio)
    labels, conds = [], []
    for sub in range(12):
        for _ in range(6):
            labels.append(sub); conds.append("nm")
        for _ in range(2):
            labels.append(sub); conds.append("bg")
        for _ in range(2):
            labels.append(sub); conds.append("cl")

    sampler = PKSampler(labels, batch_size=32, k=8, seed=1, conds=conds)
    for b_idx, batch in enumerate(sampler):
        by_sub = {}
        for idx in batch:
            by_sub.setdefault(labels[idx], set()).add(conds[idx])
        assert len(by_sub) == 4
        for sub, cs in by_sub.items():
            assert cs == {"nm", "bg", "cl"}, f"Batch {b_idx} subject {sub} missing condition: {cs}"


def test_eval_trim_dataset():
    # Verify SeqDataset accepts eval_trim cleanly without breaking existing defaults
    import tempfile, os, pandas as pd
    with tempfile.TemporaryDirectory() as td:
        csv_p = os.path.join(td, "d.csv")
        pd.DataFrame([{"subj_dir": "001", "angle_dir": "090", "start": 0, "length": 80, "label": -1}]).to_csv(csv_p, index=False)
        ds = SeqDataset(csv_p, frames_path="dummy.npy", T=30, train=False, eval_clips=5, eval_trim=0.1)
        assert ds.eval_trim == 0.1


def test_rank1_pairwise_openset():
    import numpy as np, pandas as pd
    from src.evaluation.openset_utils_v2 import rank1_openset, rank1_pairwise_openset
    # 2 subjects across 3 angles [0, 90, 180]: angle 180 of subj 0 matches subj 0 at angle 90,
    # but is swapped at angle 0 -> Pool gives 100% (picks nearest angle 90), Pairwise gives 50% at 180!
    g_df = pd.DataFrame([
        {"subject": 0, "angle": 0}, {"subject": 0, "angle": 90}, {"subject": 0, "angle": 180},
        {"subject": 1, "angle": 0}, {"subject": 1, "angle": 90}, {"subject": 1, "angle": 180},
    ])
    g_emb = np.array([
        [1, 0, 0], [0, 1, 0], [0, 1, 0],
        [0, 1, 0], [1, 0, 0], [1, 0, 0],
    ], dtype=np.float32)
    p_df = pd.DataFrame([
        {"subject": 0, "angle": 180, "cond": "nm"},
    ])
    p_emb = np.array([[0, 1, 0]], dtype=np.float32)
    pc_pool, _ = rank1_openset(g_df, g_emb, p_df, p_emb)
    pc_pw, _ = rank1_pairwise_openset(g_df, g_emb, p_df, p_emb)
    assert abs(pc_pool["nm"] - 100.0) < 1e-6
    assert abs(pc_pw["nm"] - 50.0) < 1e-6


def test_pk_view_aware_shared_and_missing_angle():
    # 8 subjects x 11 angles x conds, deliberately missing angle 90 for subject 0
    all_angles = list(range(0, 181, 18))
    labels, conds, angles = [], [], []
    for sub in range(8):
        for cond, reps in (("nm", 4), ("bg", 2), ("cl", 2)):
            for a in all_angles:
                if sub == 0 and a == 90:
                    continue
                for _ in range(reps):
                    labels.append(sub); conds.append(cond); angles.append(a)

    sampler = PKSampler(labels, batch_size=32, k=8, seed=1, conds=conds,
                        angles=angles, view_mode="shared")
    for b_idx, batch in enumerate(sampler):
        assert len(batch) == 32
        by_sub_angs = {}
        ang_to_subs = {}
        for idx in batch:
            s, a = labels[idx], angles[idx]
            by_sub_angs.setdefault(s, set()).add(a)
            ang_to_subs.setdefault(a, set()).add(s)
        assert len(by_sub_angs) == 4
        # Every subject gets at least 6 distinct views
        for s, aset in by_sub_angs.items():
            assert len(aset) >= 6, f"Batch {b_idx} sub {s} low view diversity: {aset}"
        # Shared angles must induce same-view negatives across distinct subjects
        shared_neg_views = sum(1 for subs in ang_to_subs.values() if len(subs) >= 2)
        assert shared_neg_views >= 6, f"Batch {b_idx} lacked shared same-view negatives: {ang_to_subs}"
        if b_idx >= 5:
            break


def test_cross_view_triplet_losses():
    torch.manual_seed(0)
    emb = torch.randn(8, 32, requires_grad=True)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    ang = torch.tensor([0, 36, 90, 144, 0, 36, 90, 144])

    l_hard = batch_hard_triplet_loss(emb, y, margin=0.2, ang=ang, cross_view=True, sv_neg_weight=0.5)
    l_all = batch_all_triplet_loss(emb, y, margin=0.2, ang=ang, cross_view=True, sv_neg_weight=0.5)
    assert torch.isfinite(l_hard) and l_hard.item() >= 0.0
    assert torch.isfinite(l_all) and l_all.item() >= 0.0
    (l_hard + l_all).backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()

    # Fallback when all positives share the same angle (should not produce NaN/0 from invalid masks)
    emb2 = torch.randn(8, 32, requires_grad=True)
    ang_same = torch.zeros(8, dtype=torch.long)
    l_fb = batch_hard_triplet_loss(emb2, y, margin=0.2, ang=ang_same, cross_view=True, sv_neg_weight=0.5)
    l_fb_all = batch_all_triplet_loss(emb2, y, margin=0.2, ang=ang_same, cross_view=True, sv_neg_weight=0.5)
    assert torch.isfinite(l_fb) and torch.isfinite(l_fb_all)


def test_datasets_return_angle():
    import gc, tempfile, os, numpy as np, pandas as pd, cv2
    with tempfile.TemporaryDirectory() as td:
        frames_p = os.path.join(td, "frames.npy")
        np.save(frames_p, np.zeros((10, 64, 64), dtype=np.uint8))
        gei_p = os.path.join(td, "g.png")
        cv2.imwrite(gei_p, np.zeros((64, 64), dtype=np.uint8))

        seq_csv = os.path.join(td, "seq.csv")
        pd.DataFrame([{"subj_dir": "001", "angle": 54, "angle_dir": "054", "start": 0, "length": 10, "label": 3}]).to_csv(seq_csv, index=False)
        ds_s = SeqDataset(seq_csv, frames_path=frames_p, T=6, train=True, return_angle=True)
        xs, ys, angs = ds_s[0]
        assert xs.shape == (6, 1, 64, 64) and int(ys) == 3 and int(angs) == 54
        del ds_s
        gc.collect()

        gei_csv = os.path.join(td, "gei.csv")
        pd.DataFrame([{"subj_dir": "001", "angle": 126, "angle_dir": "126", "gei_path": gei_p, "label": 2}]).to_csv(gei_csv, index=False)
        ds_g = GEIDataset(gei_csv, return_angle=True)
        xg, yg, angg = ds_g[0]
        assert xg.shape == (1, 64, 64) and int(yg) == 2 and int(angg) == 126
        # Second read hits GEIDataset._cache
        xg2, yg2, angg2 = ds_g[0]
        assert int(yg2) == 2 and int(angg2) == 126


def test_grl_view_adversarial_gradient_reversal():
    x = torch.randn(4, 16, requires_grad=True)
    y = grad_reverse(x, lambd=0.25)
    loss_g = (y * 2.0).sum()
    loss_g.backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.5))

    m = build_model("fastmt", num_classes=8, feat_dim=256)
    vh = nn.Sequential(nn.Linear(256, 32, bias=False), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 4))
    params = list(m.parameters()) + list(vh.parameters())
    opt = SAM(params, torch.optim.AdamW, rho=0.5, adaptive=True, lr=1e-3)
    crit = nn.CrossEntropyLoss()
    args = types.SimpleNamespace(
        incremental_loss=False, label_smoothing=0.0, arcface=False, arcface_s=30.0,
        arcface_m=0.35, arcface_k=1, switch_arcface_acc=0.0, arcface_warmup=0.0,
        arcface_weight=0.2, triplet_weight=1.0, triplet_margin=0.2, metric_loss="triplet",
        cross_view_triplet=True, same_view_neg_weight=0.5,
    )
    xi = torch.rand(8, 6, 1, 64, 64)
    yi = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    angi = torch.tensor([0, 90, 0, 90, 18, 108, 18, 108])
    v_tgt = torch.tensor([0, 2, 0, 2, 1, 3, 1, 3])

    m.train(); vh.train()
    enable_running_stats(m); enable_running_stats(vh)
    loss1, _, _ = compute_batch_loss(m, xi, yi, crit, args, ang=angi, view_head=vh, view_targets=v_tgt, grl_lambda=0.15)
    loss1.backward()
    assert torch.isfinite(opt._grad_norm())
    opt.first_step(zero_grad=True)

    disable_running_stats(m); disable_running_stats(vh)
    loss2, _, _ = compute_batch_loss(m, xi, yi, crit, args, ang=angi, view_head=vh, view_targets=v_tgt, grl_lambda=0.15)
    loss2.backward()
    assert torch.isfinite(opt._grad_norm())
    opt.second_step(zero_grad=True)


def test_train_sample_full_and_random():
    import gc
    import os
    import tempfile
    import numpy as np
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmp:
        frames_path = os.path.join(tmp, "frames.npy")
        csv_path = os.path.join(tmp, "train.csv")
        arr = np.random.randint(0, 255, size=(120, 64, 64), dtype=np.uint8)
        np.save(frames_path, arr)
        pd.DataFrame({
            "start": [0, 90],
            "length": [90, 12],
            "label": [0, 1],
            "angle": [0, 54],
        }).to_csv(csv_path, index=False)

        ds_full = SeqDataset(csv_path, frames_path=frames_path, T=30, train=True, train_sample="full")
        for _ in range(5):
            idx_long = ds_full._pick(90)
            assert len(idx_long) == 30
            assert np.all(np.diff(idx_long) > 0), f"Expected strictly increasing bins: {idx_long}"
            assert idx_long[0] < 5 and idx_long[-1] >= 85
            idx_short = ds_full._pick(12)
            assert len(idx_short) == 30
            assert np.all(np.diff(idx_short) >= 0)
            assert set(range(12)).issubset(set(idx_short.tolist()))
        x_long, y_long = ds_full[0]
        x_short, y_short = ds_full[1]
        assert x_long.shape == (30, 1, 64, 64) and int(y_long) == 0
        assert x_short.shape == (30, 1, 64, 64) and int(y_short) == 1

        ds_rand = SeqDataset(csv_path, frames_path=frames_path, T=30, train=True, train_sample="random")
        for _ in range(5):
            r_long = ds_rand._pick(90)
            assert len(r_long) == 30 and len(set(r_long.tolist())) == 30
            assert np.all(np.diff(r_long) > 0)
            r_short = ds_rand._pick(12)
            assert len(r_short) == 30 and np.all(np.diff(r_short) >= 0)
        xr, yr = ds_rand[0]
        assert xr.shape == (30, 1, 64, 64) and int(yr) == 0

        del ds_full, ds_rand
        gc.collect()


def test_fastresmtpart_and_vectorized_part_triplet():
    m = build_model("fastresmtpart", num_classes=12)
    x = torch.rand(4, 8, 1, 64, 64)
    part_logits, feat_pre, feat_post = m.forward_parts(x)
    assert part_logits.shape == (4, 16, 12)
    assert feat_pre.shape == (4, 16, 128)
    assert feat_post.shape == (4, 16, 128)
    emb = m.embed(x)
    assert emb.shape == (4, 2048)
    # Check per-part L2 norm == 1.0
    norms = emb.view(4, 16, 128).norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    # Check vectorized compute_metric_loss_parts matches reference loop (< 1e-5)
    torch.manual_seed(7)
    for B in (16, 72):  # 72 exercises chunking branch in triplet_all
        fp = torch.randn(B, 16, 32, requires_grad=True)
        y = torch.arange(B) % (B // 4)
        ang = torch.tensor([0, 36, 90, 144] * (B // 4), dtype=torch.long)
        for ml in ("triplet", "triplet_all"):
            for sv_w in (0.5, 1.0):
                args = types.SimpleNamespace(
                    metric_loss=ml, triplet_margin=0.2,
                    cross_view_triplet=True, same_view_neg_weight=sv_w,
                )
                got = compute_metric_loss_parts(fp, y, args, ang=ang)
                fn = batch_all_triplet_loss if ml == "triplet_all" else batch_hard_triplet_loss
                ref = torch.stack([
                    fn(fp[:, p], y, margin=0.2, ang=ang, cross_view=True, sv_neg_weight=sv_w)
                    for p in range(16)
                ]).mean()
                diff = (got - ref).abs().item()
                assert diff < 1e-5, f"Mismatch B={B}, ml={ml}, sv_w={sv_w}: got={got.item()}, ref={ref.item()}, diff={diff}"
                got.backward()
                assert fp.grad is not None and torch.isfinite(fp.grad).all()
                fp.grad = None


def test_tta_flip_and_train_postproc():
    import numpy as np
    from torch.utils.data import TensorDataset

    m = build_model("geihpp", num_classes=8, feat_dim=256)
    x = torch.rand(6, 1, 64, 64)
    y = torch.zeros(6, dtype=torch.long)
    ds = TensorDataset(x, y)
    dev = torch.device("cpu")
    e0 = extract_embeddings(m, ds, dev, batch_size=3, tta_flip=False)
    e1 = extract_embeddings(m, ds, dev, batch_size=3, tta_flip=True)
    assert e0.shape == (6, 256) and e1.shape == (6, 256)
    assert np.isfinite(e1).all()
    assert not np.allclose(e0, e1)

    # Also test 6D multi-clip input
    m_seq = build_model("fastmt", num_classes=8, feat_dim=256)
    xs = torch.rand(2, 3, 6, 1, 64, 64)
    ds_s = TensorDataset(xs, torch.zeros(2, dtype=torch.long))
    es = extract_embeddings(m_seq, ds_s, dev, batch_size=2, tta_flip=True)
    assert es.shape == (2, 256) and np.isfinite(es).all()

    rng = np.random.default_rng(0)
    tr = rng.normal(size=(100, 32)).astype(np.float32) + 0.5
    te = rng.normal(size=(10, 32)).astype(np.float32) + 0.5
    for mode in ("none", "center", "whiten"):
        st = fit_train_postproc(tr, mode=mode, reg=1e-2, alpha=0.5)
        out = apply_postproc(te, st)
        assert out.shape == (10, 32) and np.isfinite(out).all()
        n = np.linalg.norm(out, axis=1)
        assert np.allclose(n, 1.0, atol=1e-4)


def test_hubness_norm_phase1():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(123)
    tr = rng.normal(size=(40, 16)).astype(np.float32)
    g = rng.normal(size=(12, 16)).astype(np.float32)
    p = rng.normal(size=(18, 16)).astype(np.float32)
    g_df = pd.DataFrame({"subject": np.repeat(np.arange(3), 4), "angle": np.tile([0, 36, 90, 144], 3)})
    p_df = pd.DataFrame({
        "subject": np.tile(np.arange(3), 6),
        "angle": np.repeat([0, 36, 90], 6),
        "cond": ["nm", "nm", "nm", "bg", "bg", "cl"] * 3,
    })
    assert fit_train_hubness(tr, g, mode="none") is None
    for mode in ("csls", "dis"):
        pen = fit_train_hubness(tr, g, mode=mode, k=5)
        assert pen.shape == (12,) and np.isfinite(pen).all()
        r1, _ = rank1_openset(g_df, g, p_df, p, hubness_pen=pen, hub_alpha=0.5)
        pw, _ = rank1_pairwise_openset(g_df, g, p_df, p, hubness_pen=pen, hub_alpha=0.5)
        assert 0.0 <= r1["mean"] <= 100.0 and 0.0 <= pw["mean"] <= 100.0


def test_phase2_research_modules():
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    dev = torch.device("cpu")

    # 1. Friendly-ASAM (CVPR 2024)
    m = build_model("geihpp", num_classes=8, feat_dim=64)
    opt = SAM(m.parameters(), torch.optim.AdamW, rho=0.5, adaptive=True,
              friendly=True, friendly_lambda=0.9, friendly_sigma=1.0, lr=1e-3)
    x = torch.rand(8, 1, 64, 64)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    ang = torch.tensor([0, 90, 0, 90, 18, 108, 18, 108])
    is_nm = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0])
    crit = nn.CrossEntropyLoss()

    l1 = crit(m(x), y)
    l1.backward()
    opt.first_step(zero_grad=True)
    l2 = crit(m(x), y)
    l2.backward()
    opt.second_step(zero_grad=True)
    assert any("grad_ema" in opt.state[p] for p in m.parameters())

    # 2. ViewAwareXBM + Triplet/TripletAll + RTM
    xbm = ViewAwareXBM(max_size=12, feat_dim=64, device=dev)
    xbm.enqueue(torch.randn(8, 64), y, ang)
    xbm.enqueue(torch.randn(8, 64), y, ang)  # wrap-around
    zb, yb, ab = xbm.get()
    assert zb.shape == (12, 64) and yb.shape == (12,) and ab.shape == (12,)
    emb = torch.randn(8, 64, requires_grad=True)
    for ml in ("triplet", "triplet_all"):
        a_t = types.SimpleNamespace(metric_loss=ml, triplet_margin=0.2, cross_view_triplet=True, same_view_neg_weight=0.5)
        tl = compute_metric_loss(emb, y, a_t, ang=ang, bank=(zb, yb, ab))
        assert torch.isfinite(tl)
        tl.backward()
        assert emb.grad is not None and torch.isfinite(emb.grad).all()
        emb.grad = None
    rl = compute_rtm_loss(emb, y, ang=ang, bank=(zb, yb, ab), beta=10.0)
    assert torch.isfinite(rl)
    rl.backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
    emb.grad = None

    # 3. OPL & KoLeo
    ol = compute_opl_loss(emb, y, gamma=0.5)
    kl = compute_koleo_loss(emb, y)
    assert torch.isfinite(ol) and torch.isfinite(kl)
    (ol + kl).backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
    emb.grad = None

    # 4. Canonical NM->CL Aligner
    ca = CanonicalNMAligner(num_classes=8, feat_dim=64, momentum=0.9, device=dev)
    ca.update(torch.randn(8, 64), y, is_nm)
    cl = ca.loss(emb, y, is_nm)
    assert torch.isfinite(cl)
    cl.backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()

    # 5. QACE dynamic margin on Sub-Center ArcFace
    m_arc = build_model("geihpp", num_classes=24, feat_dim=64)  # 8*3
    qt = QualityMarginTracker()
    a_q = types.SimpleNamespace(
        incremental_loss=False, label_smoothing=0.0, arcface=True, arcface_s=30.0,
        arcface_m=0.15, arcface_k=3, switch_arcface_acc=95.0, arcface_warmup=10.0,
        arcface_weight=0.25, triplet_weight=1.0, triplet_margin=0.2, metric_loss="triplet_all",
        cross_view_triplet=True, same_view_neg_weight=0.5, grl_weight=0.0,
        logit_norm_tau=0.0, qace=True, qace_m=0.0, qace_h=0.333,
        rtm_weight=0.2, rtm_beta=10.0, opl_weight=0.5, opl_gamma=0.5,
        koleo_weight=0.05, canon_weight=0.2,
    )
    lq, _, eq = compute_batch_loss(
        m_arc, x, y, crit, a_q, active_arcface=True, cur_m=0.15, ang=ang,
        bank=(zb, yb, ab), is_nm=is_nm, canon_aligner=ca, qace_tracker=qt, update_qace=True,
    )
    assert torch.isfinite(lq) and eq.shape == (8, 64)
    lq.backward()

    # 6. LogitNorm (no ArcFace)
    a_ln = types.SimpleNamespace(
        incremental_loss=False, label_smoothing=0.1, arcface=False, arcface_s=30.0,
        arcface_m=0.0, arcface_k=1, switch_arcface_acc=0.0, arcface_warmup=0.0,
        arcface_weight=0.0, triplet_weight=1.0, triplet_margin=0.2, metric_loss="triplet_all",
        cross_view_triplet=True, same_view_neg_weight=0.5, grl_weight=0.0,
        logit_norm_tau=0.07, qace=False, qace_m=0.0, qace_h=0.333,
        rtm_weight=0.0, rtm_beta=10.0, opl_weight=0.0, opl_gamma=0.5,
        koleo_weight=0.0, canon_weight=0.0,
    )
    lln, _, _ = compute_batch_loss(m, x, y, crit, a_ln, ang=ang)
    assert torch.isfinite(lln)
    lln.backward()

    # 7. SWAD + recompute_bn_stats
    sw = SWADAccumulator(start_epoch=1, patience=2, step_freq=1)
    sw.on_step(m, epoch=1)
    sw.on_val(m, epoch=1, val_score=70.0)
    sw.on_step(m, epoch=2)
    sw.on_val(m, epoch=2, val_score=72.0)
    assert sw.has_average()
    avg_sd = sw.get_averaged_state(m.state_dict())
    m.load_state_dict(avg_sd, strict=True)
    recompute_bn_stats(m, DataLoader(TensorDataset(x, y), batch_size=4), dev, max_batches=2)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            assert torch.isfinite(mod.running_mean).all() and torch.isfinite(mod.running_var).all()


def test_fastresmtdy_and_coatflip():
    torch.manual_seed(42)
    m = build_model("fastresmtdy", num_classes=64, feat_dim=1024)
    # Zero 1x1 Conv2d (ROCm MIOpen safety)
    conv1x1 = [n for n, mod in m.named_modules() if isinstance(mod, nn.Conv2d) and tuple(mod.kernel_size) == (1, 1)]
    assert not conv1x1, f"Found 1x1 Conv2d in fastresmtdy: {conv1x1}"
    n_params = sum(p.numel() for p in m.parameters())
    assert 2_200_000 <= n_params <= 4_200_000, f"Unexpected param count: {n_params}"

    x = torch.rand(4, 6, 1, 64, 64)
    logits, emb = m(x, return_embed=True)
    assert logits.shape == (4, 64) and emb.shape == (4, 1024)
    logits.sum().backward()

    # Verify coatflip mirrors angles properly and preserves ang=None API
    xa = torch.arange(64, dtype=torch.float32).view(1, 1, 1, 1, 64).expand(24, 2, 1, 16, 64).clone() / 64.0
    ang = torch.tensor([0, 18, 36, 54, 72, 90, 108, 126, 144, 162, 180, -1] * 2, dtype=torch.long)
    out_only = augment_gait_batch(xa, "coatflip")
    assert out_only.shape == xa.shape
    out_x, out_ang = augment_gait_batch(xa, "coatflip", ang=ang)
    assert out_x.shape == xa.shape and out_ang.shape == ang.shape
    # Every valid angle must be either unchanged or mirrored to 180 - ang
    for a0, a1 in zip(ang.tolist(), out_ang.tolist()):
        if 0 <= a0 <= 180:
            assert a1 in (a0, 180 - a0)
        else:
            assert a1 == a0
    assert (out_ang != ang).any(), "Expected at least one angle to be flipped across 24 samples"


def test_deepgaitl2_rocm_safe_and_size():
    torch.manual_seed(7)
    m = build_model("deepgaitl2", num_classes=64, feat_dim=1024)
    bad_2d = [n for n, mod in m.named_modules() if isinstance(mod, nn.Conv2d) and tuple(mod.kernel_size) == (1, 1)]
    bad_3d = [n for n, mod in m.named_modules() if isinstance(mod, nn.Conv3d) and tuple(mod.kernel_size) == (1, 1, 1)]
    assert not bad_2d and not bad_3d, f"Found 1x1 convs: 2d={bad_2d}, 3d={bad_3d}"
    n_params = sum(p.numel() for p in m.parameters())
    assert 7_000_000 <= n_params <= 11_500_000, f"Unexpected param count: {n_params}"

    x = torch.rand(4, 6, 1, 64, 64)
    m.train()
    logits, emb = m(x, return_embed=True)
    assert logits.shape == (4, 64) and emb.shape == (4, 1024)
    logits.sum().backward()
    m.eval()
    with torch.no_grad():
        e = m.embed(x)
        assert e.shape == (4, 1024) and torch.isfinite(e).all()


def test_deepgaitl2part_and_deepgaitl3():
    torch.manual_seed(11)
    for name, lo, hi, fdim in [
        ("deepgaitl2part", 8_000_000, 12_000_000, 2048),
        ("deepgaitl3", 14_000_000, 21_000_000, 1024),
    ]:
        m = build_model(name, num_classes=64, feat_dim=fdim)
        bad_2d = [n for n, mod in m.named_modules() if isinstance(mod, nn.Conv2d) and tuple(mod.kernel_size) == (1, 1)]
        bad_3d = [n for n, mod in m.named_modules() if isinstance(mod, nn.Conv3d) and tuple(mod.kernel_size) == (1, 1, 1)]
        assert not bad_2d and not bad_3d, f"{name} has 1x1 convs: 2d={bad_2d}, 3d={bad_3d}"
        n_params = sum(p.numel() for p in m.parameters())
        assert lo <= n_params <= hi, f"{name} unexpected params: {n_params}"

        m.set_grad_ckpt(True)
        m.train()
        x = torch.rand(4, 6, 1, 64, 64)
        y = torch.tensor([0, 0, 1, 1])
        ang = torch.tensor([0, 90, 0, 90])
        if hasattr(m, "forward_parts"):
            pl, fp, fpost = m.forward_parts(x)
            assert pl.shape == (4, 16, 64) and fp.shape == (4, 16, 128) and fpost.shape == (4, 16, 128)
            a_p = types.SimpleNamespace(metric_loss="triplet_all", triplet_margin=0.2, cross_view_triplet=True, same_view_neg_weight=1.0)
            loss = pl.mean() + compute_metric_loss_parts(fp, y, a_p, ang=ang)
        else:
            logits, emb = m(x, return_embed=True)
            assert logits.shape == (4, 64) and emb.shape == (4, fdim)
            loss = logits.mean()
        loss.backward()


def test_cautious_rkd_and_coatpartflip():
    torch.manual_seed(3)
    m = build_model("geihpp", num_classes=8, feat_dim=64)
    x = torch.rand(4, 1, 64, 64)
    y = torch.tensor([0, 1, 2, 3])
    crit = nn.CrossEntropyLoss()

    # Standalone CautiousAdamW
    opt = CautiousAdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    crit(m(x), y).backward()
    opt.step()
    opt.zero_grad()

    # CautiousAdamW inside SAM(adaptive=True)
    sopt = SAM(m.parameters(), CautiousAdamW, rho=0.5, adaptive=True, lr=1e-3, weight_decay=1e-4)
    crit(m(x), y).backward()
    sopt.first_step(zero_grad=True)
    crit(m(x), y).backward()
    sopt.second_step(zero_grad=True)

    # Relational KD across mismatched embedding dims (256 vs 2048)
    zs = torch.randn(8, 256, requires_grad=True)
    zt = torch.randn(8, 2048)
    rkd = compute_rkd_loss(zs, zt)
    assert torch.isfinite(rkd)
    rkd.backward()
    assert zs.grad is not None and torch.isfinite(zs.grad).all()

    # coatpartflip angle mirroring & should_tta_flip helper
    xa = torch.rand(16, 2, 1, 16, 64)
    ang = torch.tensor([0, 18, 36, 54, 72, 90, 108, 126, 144, 162, 180, -1, 36, 144, 18, 162], dtype=torch.long)
    ox, oa = augment_gait_batch(xa, "coatpartflip", ang=ang)
    assert ox.shape == xa.shape and oa.shape == ang.shape
    for a0, a1 in zip(ang.tolist(), oa.tolist()):
        assert (a1 in (a0, 180 - a0)) if 0 <= a0 <= 180 else (a1 == a0)
    assert (oa != ang).any()
    assert should_tta_flip({"aug": "coatflip"}) and should_tta_flip({"aug": "coatpartflip"})
    assert should_tta_flip({"aug": "fullpart"}) and not should_tta_flip({"aug": "coat"})


def test_deepgaitm_and_mpart():
    torch.manual_seed(7)
    x = torch.rand(2, 4, 1, 64, 64)
    for name, fdim, is_part in (("deepgaitm", 1024, False), ("deepgaitmpart", 2048, True)):
        m = build_model(name, num_classes=64, feat_dim=fdim)
        n_params = sum(p.numel() for p in m.parameters())
        assert 2_500_000 <= n_params <= 5_000_000, f"{name} params={n_params} out of [2.5M, 5.0M]"
        for mod in m.modules():
            if isinstance(mod, nn.Conv2d):
                assert mod.kernel_size != (1, 1), f"{name} has 1x1 Conv2d!"
            if isinstance(mod, nn.Conv3d):
                assert mod.kernel_size != (1, 1, 1), f"{name} has 1x1 Conv3d!"
        m.set_grad_ckpt(True)
        m.train()
        logits, emb = m(x, return_embed=True)
        assert logits.shape == (2, 64) and emb.shape == (2, fdim)
        if is_part:
            pl, fp, fpo = m.forward_parts(x)
            assert pl.shape == (2, 16, 64) and fp.shape[0] == 2 and fpo.shape[0] == 2
            loss = pl.mean()
        else:
            loss = logits.mean()
        loss.backward()
        m.eval()
        with torch.no_grad():
            e2 = m.embed(x)
            assert e2.shape == (2, fdim) and torch.isfinite(e2).all()
        print(f"MID_MODEL_OK {name}: params={n_params:,}")
