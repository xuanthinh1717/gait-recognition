import types
import torch
import torch.nn as nn

from src.datasets.gait_dataset_v2 import SeqDataset
from src.evaluation.openset_utils_v2 import build_model
from src.training.augment import augment_gait_batch
from src.training.sam import SAM, disable_running_stats, enable_running_stats
from src.training.sophia import SophiaG
from src.training.train_v2 import PKSampler, batch_all_triplet_loss, compute_batch_loss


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
