"""
openset_utils_v2.py

Ham dung chung cho train_v2.py va evaluate_openset_v2.py:
    build_model, make_dataset, extract_embeddings, rank1_openset
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.cnn_gei_v2 import GEIEmbedCNN
from src.models.cnn_lstm_v2 import CNNLSTM
from src.models.resnet_hpp_v2 import ResGEIHPP, ResSeqHPP
from src.models.deepgait_p3d_v2 import ResGEIPart, GaitBasePart, DeepGaitP3D
from src.models.fast_gait_v2 import (FastSetHPP, FastMTHPP, FastMTPart, FastBiLSTMHPP,
                                     FastPartAttnHPP, FastGLHPP, FastResHPP, FastResMTHPP,
                                     FastResMTPart, FastResMTDyHPP, DeepGaitL2HPP,
                                     DeepGaitL2Part, DeepGaitL3HPP, DeepGaitMHPP,
                                     DeepGaitMPart)
from src.datasets.gait_dataset_v2 import GEIDataset, SeqDataset

CONDS = ("nm", "bg", "cl")
DEFAULT_DROPOUT = {
    "gei": 0.1, "lstm": 0.3, "mean": 0.3,
    "geihpp": 0.2, "meanhpp": 0.2, "bilstmhpp": 0.2,
    "geipart": 0.2, "gaitbase": 0.2, "deepgaitp3d": 0.2,
    "fastset": 0.2, "fastmt": 0.2, "fastmtpart": 0.2, "fastbilstm": 0.2,
    "fastpartattn": 0.2, "fastgl": 0.2, "fastres": 0.2, "fastresmt": 0.2,
    "fastresmtpart": 0.2, "fastresmtdy": 0.2, "deepgaitl2": 0.3,
    "deepgaitl2part": 0.3, "deepgaitl3": 0.35,
    "deepgaitm": 0.3, "deepgaitmpart": 0.3,
}
DEFAULT_FEAT_DIM = {
    "gei": 1024, "lstm": 256, "mean": 256,
    "geihpp": 1024, "meanhpp": 1024, "bilstmhpp": 1024,
    "geipart": 1024, "gaitbase": 1024, "deepgaitp3d": 1024,
    "fastset": 1024, "fastmt": 1024, "fastmtpart": 1024, "fastbilstm": 1024,
    "fastpartattn": 1024, "fastgl": 1024, "fastres": 1024, "fastresmt": 1024,
    "fastresmtpart": 2048, "fastresmtdy": 1024, "deepgaitl2": 1024,
    "deepgaitl2part": 2048, "deepgaitl3": 1024,
    "deepgaitm": 1024, "deepgaitmpart": 2048,
}
FLIP_AUG_MODES = ("flip", "coatflip", "coatpartflip", "full", "fullpart")


def should_tta_flip(ckpt_args):
    """Chi bat Horizontal Flip TTA cho model duoc train co Flip."""
    return str((ckpt_args or {}).get("aug", "none")) in FLIP_AUG_MODES


def build_model(name, num_classes, dropout=None, pool="mean", feat_dim=None, lstm_layers=1):
    dropout = DEFAULT_DROPOUT[name] if dropout is None else dropout
    feat_dim = DEFAULT_FEAT_DIM[name] if feat_dim is None else feat_dim
    if name == "gei":
        return GEIEmbedCNN(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "geihpp":
        return ResGEIHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "meanhpp":
        return ResSeqHPP(num_classes=num_classes, temporal="mean", feat_dim=feat_dim, dropout=dropout)
    if name == "bilstmhpp":
        return ResSeqHPP(num_classes=num_classes, temporal="bilstm", feat_dim=feat_dim, dropout=dropout)
    if name == "geipart":
        return ResGEIPart(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "gaitbase":
        return GaitBasePart(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "deepgaitp3d":
        return DeepGaitP3D(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastset":
        return FastSetHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastmt":
        return FastMTHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastmtpart":
        return FastMTPart(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastbilstm":
        return FastBiLSTMHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastpartattn":
        return FastPartAttnHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastgl":
        return FastGLHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastres":
        return FastResHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastresmt":
        return FastResMTHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastresmtpart":
        return FastResMTPart(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "fastresmtdy":
        return FastResMTDyHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "deepgaitl2":
        return DeepGaitL2HPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "deepgaitl2part":
        return DeepGaitL2Part(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "deepgaitl3":
        return DeepGaitL3HPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "deepgaitm":
        return DeepGaitMHPP(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    if name == "deepgaitmpart":
        return DeepGaitMPart(num_classes=num_classes, feat_dim=feat_dim, dropout=dropout)
    return CNNLSTM(num_classes, temporal=name, feat_dim=feat_dim, dropout=dropout,
                   pool=pool, lstm_layers=lstm_layers)


def make_dataset(name, csv_file, frames_path, T, train, eval_sample="center",
                 ff_gei_m=0, eval_clips=1, return_uint8=False, aug_temporal=False,
                 eval_trim=0.0, return_angle=False, train_sample="clip", return_cond=False):
    if name in ("gei", "geihpp", "geipart"):
        return GEIDataset(csv_file, frames_path=frames_path, return_uint8=return_uint8,
                          return_angle=return_angle, return_cond=return_cond)
    return SeqDataset(csv_file, frames_path=frames_path, T=T, train=train,
                      eval_sample=eval_sample, ff_gei_m=ff_gei_m,
                      eval_clips=eval_clips, return_uint8=return_uint8,
                      aug_temporal=aug_temporal, eval_trim=eval_trim,
                      return_angle=return_angle, train_sample=train_sample,
                      return_cond=return_cond)


def make_loader(dataset, batch_size, num_workers=0, pin_memory=False,
                shuffle=False, drop_last=False, batch_sampler=None, generator=None,
                worker_init_fn=None, persistent=False):
    """Tao DataLoader; bat persistent_workers khi tai su dung qua nhieu epoch."""
    kw = dict(num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0 and persistent:
        kw["persistent_workers"] = True
    if batch_sampler is not None:
        return DataLoader(dataset, batch_sampler=batch_sampler,
                          worker_init_fn=worker_init_fn, generator=generator, **kw)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      worker_init_fn=worker_init_fn, generator=generator, **kw)


def to_float_input(x, device):
    """Chuyen tensor (ke ca uint8 tu DataLoader) len GPU va chuan hoa [0, 1]."""
    x = x.to(device, non_blocking=True)
    return x.float().mul_(1.0 / 255.0) if x.dtype == torch.uint8 else x


@torch.no_grad()
def extract_embeddings(model, dataset, device, batch_size=32, num_workers=0,
                       loader=None, amp=False, tta_flip=False):
    """Tra ve (N, D) theo dung thu tu dong cua dataset.df.
    Neu tta_flip=True: lay trung binh L2-normalized giua anh goc va anh lat ngang.
    """
    net = model.module if hasattr(model, "module") else model
    net.eval()
    if loader is None:
        loader = make_loader(dataset, batch_size=batch_size, num_workers=num_workers,
                             pin_memory=(device.type == "cuda"), shuffle=False)
    use_amp = amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and getattr(torch.version, "hip", None)) else torch.float16
    out = []
    for batch in loader:
        x = batch[0]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if x.dim() == 6:  # Multi-clip averaging: (B, K, T, 1, S, S)
                B, K = x.shape[:2]
                xf = to_float_input(x.flatten(0, 1), device)
                emb = F.normalize(net.embed(xf).float(), p=2, dim=1)
                if tta_flip:
                    emb_f = F.normalize(net.embed(torch.flip(xf, dims=[-1])).float(), p=2, dim=1)
                    emb = F.normalize(emb + emb_f, p=2, dim=1)
                emb = emb.view(B, K, -1).mean(dim=1).cpu()
            else:
                xf = to_float_input(x, device)
                emb = net.embed(xf).float()
                if tta_flip:
                    emb_o = F.normalize(emb, p=2, dim=1)
                    emb_f = F.normalize(net.embed(torch.flip(xf, dims=[-1])).float(), p=2, dim=1)
                    emb = F.normalize(emb_o + emb_f, p=2, dim=1)
                emb = emb.cpu()
        out.append(emb)
    return torch.cat(out).numpy()


def _l2norm(a):
    return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)


def fit_train_postproc(train_emb, mode="center", reg=1e-2, alpha=0.5):
    """Fit Centering / ZCA Power-Whitening thuan tren embedding tap Train (khong leak Test)."""
    if mode == "none":
        return {"mode": "none", "mu": None, "W": None}
    X = _l2norm(np.asarray(train_emb, dtype=np.float64))
    mu = X.mean(axis=0)
    if mode == "center":
        return {"mode": "center", "mu": mu.astype(np.float32), "W": None}
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(1, len(Xc))
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_pow = (np.clip(eigvals, 0.0, None) + float(reg)) ** (-float(alpha))
    W = (eigvecs * inv_pow[None, :]) @ eigvecs.T
    return {"mode": "whiten", "mu": mu.astype(np.float32), "W": W.astype(np.float32)}


def apply_postproc(emb, state):
    """Ap dung trang thai post-processing da fit tren Train va chuan hoa L2 lai."""
    X = _l2norm(np.asarray(emb, dtype=np.float32))
    if state is None or state.get("mode", "none") == "none":
        return X
    X = X - state["mu"]
    if state["mode"] == "whiten" and state.get("W") is not None:
        X = X @ state["W"]
    return _l2norm(X)


def fit_train_hubness(train_emb, g_emb, mode="csls", k=10, temp=10.0):
    """Uoc luong do hubness cua tung mau gallery thuan tren embedding tap Train (QB-Norm / CSLS-Train)."""
    if mode is None or mode == "none":
        return None
    tr = _l2norm(np.asarray(train_emb, dtype=np.float32))
    g = _l2norm(np.asarray(g_emb, dtype=np.float32))
    S_tg = tr @ g.T  # (N_tr, N_g)
    if mode == "csls":
        kk = min(max(1, int(k)), S_tg.shape[0])
        return np.partition(S_tg, S_tg.shape[0] - kk, axis=0)[-kk:].mean(axis=0).astype(np.float32)
    if mode == "dis":
        t = float(temp)
        m = S_tg.max(axis=0)
        pen = m + np.log(np.mean(np.exp((S_tg - m[None, :]) * t), axis=0) + 1e-12) / t
        return pen.astype(np.float32)
    raise ValueError(f"Unknown hubness mode: {mode}")


_GPU_SIM_THRESHOLD = 200_000


def _argmax_cosine_sim(p_sub_mat, g_mat, pen=None, hub_alpha=0.5, mask_cols=None,
                       g_t=None, pen_t=None, use_gpu=True, chunk_size=4096):
    """Tinh argmax(p @ g.T - hub_alpha * pen) theo chunk GPU khi ma tran du lon, fallback CPU."""
    if use_gpu and g_t is not None:
        try:
            n_p = p_sub_mat.shape[0]
            out = np.empty(n_p, dtype=np.int64)
            mask_t = (torch.from_numpy(mask_cols).to(g_t.device)
                      if mask_cols is not None else None)
            with torch.no_grad():
                for s in range(0, n_p, chunk_size):
                    e = min(n_p, s + chunk_size)
                    p_t = torch.from_numpy(p_sub_mat[s:e]).to(g_t.device, dtype=torch.float32)
                    sim = p_t @ g_t.T
                    if pen_t is not None:
                        sim = sim - float(hub_alpha) * pen_t.unsqueeze(0)
                    if mask_t is not None:
                        sim[:, mask_t] = float("-inf")
                    out[s:e] = sim.argmax(dim=1).cpu().numpy()
            return out
        except RuntimeError:
            pass
    sim = p_sub_mat @ g_mat.T
    if pen is not None:
        sim = sim - float(hub_alpha) * pen[None, :]
    if mask_cols is not None:
        sim[:, mask_cols] = -np.inf
    return sim.argmax(axis=1)


def rank1_openset(g_df, g_emb, p_df, p_emb, hubness_pen=None, hub_alpha=0.5,
                  use_gpu=True, chunk_size=4096):
    """
    Rank-1 chuan gallery-probe, khoang cach cosine.
    Voi moi (dieu kien probe, goc probe): gallery = moi mau gallery o goc KHAC goc probe;
    probe dung neu gallery gan nhat cung subject. Rank-1 cua mot dieu kien =
    trung binh qua cac goc probe.

    Tra ve (per_cond, per_angle):
        per_cond  = {"nm":..., "bg":..., "cl":..., "mean":...}   (don vi %)
        per_angle = {cond: {angle: acc}}
    """
    g, p = _l2norm(g_emb), _l2norm(p_emb)
    pen = np.asarray(hubness_pen, dtype=np.float32) if hubness_pen is not None else None
    g_sub, g_ang = g_df["subject"].to_numpy(), g_df["angle"].to_numpy()
    p_sub, p_ang = p_df["subject"].to_numpy(), p_df["angle"].to_numpy()
    p_cond = p_df["cond"].to_numpy()

    can_gpu = bool(use_gpu and torch.cuda.is_available() and (p.shape[0] * g.shape[0] >= _GPU_SIM_THRESHOLD))
    g_t = pen_t = None
    if can_gpu:
        try:
            g_t = torch.from_numpy(g).to("cuda", dtype=torch.float32)
            pen_t = torch.from_numpy(pen).to("cuda", dtype=torch.float32) if pen is not None else None
        except RuntimeError:
            g_t = pen_t = None

    try:
        per_angle = {}
        for cond in CONDS:
            cm = p_cond == cond
            if not cm.any():
                continue
            res = {}
            for ang in sorted(set(p_ang[cm])):
                idx = np.where(cm & (p_ang == ang))[0]
                if not (g_ang != ang).any():            # khong con gallery nao khac goc
                    continue
                same_mask = (g_ang == ang)
                nn = _argmax_cosine_sim(
                    p[idx], g, pen=pen, hub_alpha=hub_alpha, mask_cols=same_mask,
                    g_t=g_t, pen_t=pen_t, use_gpu=(g_t is not None), chunk_size=chunk_size,
                )
                res[int(ang)] = float((g_sub[nn] == p_sub[idx]).mean() * 100)
            per_angle[cond] = res
    finally:
        del g_t, pen_t

    per_cond = {c: float(np.mean(list(r.values()))) for c, r in per_angle.items()}
    per_cond["mean"] = float(np.mean([per_cond[c] for c in per_angle]))
    return per_cond, per_angle


def rank1_pairwise_openset(g_df, g_emb, p_df, p_emb, hubness_pen=None, hub_alpha=0.5,
                           use_gpu=True, chunk_size=4096):
    """
    Rank-1 chuan bai bao CASIA-B / OpenGait (Pairwise Cross-View, vd 11x10 = 110 cap goc).
    Voi moi (dieu kien probe, goc probe), danh gia RIENG RE voi tung goc gallery != goc probe,
    sau do lay trung binh cong qua cac goc gallery con lai roi trung binh qua tat ca goc probe.
    """
    g, p = _l2norm(g_emb), _l2norm(p_emb)
    pen = np.asarray(hubness_pen, dtype=np.float32) if hubness_pen is not None else None
    g_sub, g_ang = g_df["subject"].to_numpy(), g_df["angle"].to_numpy()
    p_sub, p_ang = p_df["subject"].to_numpy(), p_df["angle"].to_numpy()
    p_cond = p_df["cond"].to_numpy()
    g_angs = sorted(set(g_ang))
    g_idx_by_ang = {int(ga): np.where(g_ang == ga)[0] for ga in g_angs}

    can_gpu = bool(use_gpu and torch.cuda.is_available() and (p.shape[0] * g.shape[0] >= _GPU_SIM_THRESHOLD))
    g_t_by_ang = {}
    pen_t_by_ang = {}
    if can_gpu:
        try:
            for ga, g_idx in g_idx_by_ang.items():
                g_t_by_ang[ga] = torch.from_numpy(g[g_idx]).to("cuda", dtype=torch.float32)
                if pen is not None:
                    pen_t_by_ang[ga] = torch.from_numpy(pen[g_idx]).to("cuda", dtype=torch.float32)
        except RuntimeError:
            g_t_by_ang.clear()
            pen_t_by_ang.clear()

    try:
        per_angle = {}
        for cond in CONDS:
            cm = p_cond == cond
            if not cm.any():
                continue
            res = {}
            for pa in sorted(set(p_ang[cm])):
                p_idx = np.where(cm & (p_ang == pa))[0]
                pair_accs = []
                for ga, g_idx in g_idx_by_ang.items():
                    if ga == int(pa):
                        continue
                    g_t = g_t_by_ang.get(ga)
                    pen_t = pen_t_by_ang.get(ga)
                    nn = _argmax_cosine_sim(
                        p[p_idx], g[g_idx],
                        pen=(pen[g_idx] if pen is not None else None),
                        hub_alpha=hub_alpha, mask_cols=None,
                        g_t=g_t, pen_t=pen_t,
                        use_gpu=(g_t is not None), chunk_size=chunk_size,
                    )
                    pair_accs.append(float((g_sub[g_idx[nn]] == p_sub[p_idx]).mean() * 100))
                if pair_accs:
                    res[int(pa)] = float(np.mean(pair_accs))
            per_angle[cond] = res
    finally:
        g_t_by_ang.clear()
        pen_t_by_ang.clear()

    per_cond = {c: float(np.mean(list(r.values()))) for c, r in per_angle.items()}
    per_cond["mean"] = float(np.mean([per_cond[c] for c in per_angle]))
    return per_cond, per_angle
