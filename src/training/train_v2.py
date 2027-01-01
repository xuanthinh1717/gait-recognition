"""
train_v2.py

Train bang softmax tren cac nguoi train; CHON EPOCH bang Rank-1 open-set
(embedding + cosine) tren cac nguoi validation giu rieng. Khong dung nguoi test.

Vi du:
    python -m src.training.train_v2 --model gei  --seed 1
    python -m src.training.train_v2 --model lstm --seed 1
    python -m src.training.train_v2 --model lstm --seed 1 --tag v2 \
        --clip_grad 1.0 --weight_decay 1e-4 --dropout 0.3 --incremental_loss

Tuy chon moi (MAC DINH TAT, nen ket qua cu van tai tao duoc):
    --tag               them hau to vao ten run, de cac bien the khong de len nhau
    --clip_grad X       cat chuan gradient (0 = tat)
    --weight_decay X    >0 thi dung AdamW (0 = Adam nhu cu)
    --warmup_epochs N   tang lr tuyen tinh trong N epoch dau (tinh theo tung iteration)
    --incremental_loss  (chi lstm) loss o MOI buoc thoi gian, trong so t^2 (kieu GaitNet)
    --emb_pool last     (chi lstm) embedding lay o buoc cuoi thay vi trung binh
    --triplet_weight X  trong so Batch-Hard Cosine Triplet Loss (>0 se bat PKSampler)
    --triplet_margin M  bien do margin cho Triplet Loss (mac dinh 0.2)
    --pk_k K            so video moi nguoi trong 1 batch khi dung Triplet Loss (mac dinh 4)
    --label_smoothing S label smoothing cho CrossEntropyLoss (mac dinh 0.0)
    --decay_acc A       khi train_acc >= A (%) thi bat dau giam lr theo cosine ve min_lr (0 = tat)
    --min_lr L          lr toi thieu khi giam lr (mac dinh 1e-5)
    --ff_gei_m M        ban kinh cua so truot ff-GEI (2*M+1 frame quanh moi buoc, 0 = frame thuong)
    --lstm_layers N     so tang LSTM chong len nhau (mac dinh 1; bai bao Conv-LSTM dung 3)
    --optimizer OPT     bo toi uu: adam (mac dinh), sam, hoac asam
    --metric_loss LOSS  ham metric loss khi triplet_weight > 0: triplet (mac dinh) hoac supcon
    --arcface           dung ArcFace / Sub-Center ArcFace thay cho Linear head thuong
    --arcface_s S       ban kinh mat cau s cua ArcFace (mac dinh 30.0)
    --arcface_m M       bien do goc margin m (radian) cua ArcFace (mac dinh 0.35)
    --arcface_k K       so tam con moi lop cho Sub-Center ArcFace (mac dinh 1 = ArcFace chuan)

Dau ra (khong de len ban cu):
    outputs_v2/casiab_<model>[_<tag>]_seed<N>.pth
    logs_v2/casiab_<model>[_<tag>]_seed<N>.csv
"""
import argparse
from collections import defaultdict
import csv
import json
import math
import os
import random
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Sampler

from src.evaluation.openset_utils_v2 import (DEFAULT_FEAT_DIM, build_model, extract_embeddings,
                                              make_dataset, make_loader, rank1_openset,
                                              rank1_pairwise_openset, should_tta_flip, to_float_input)
from src.training.augment import AUG_CHOICES, augment_gait_batch
from src.training.cautious import CautiousAdamW
from src.training.sam import SAM, disable_running_stats, enable_running_stats
from src.training.sophia import SophiaG


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def _sample_stratified_angles(rng, angles_sorted, k):
    """Chon k goc nhin phan tang trai deu vong tron goc (xoay vong ngau nhien tranh thien vi dau/cuoi)."""
    m = len(angles_sorted)
    if m == 0:
        return []
    shift = rng.randrange(m)
    rot = angles_sorted[shift:] + angles_sorted[:shift]
    if k <= m:
        out = []
        for i in range(k):
            lo = (i * m) // k
            hi = ((i + 1) * m) // k
            out.append(rot[lo] if hi - lo <= 1 else rng.choice(rot[lo:hi]))
        rng.shuffle(out)
        return out
    out = list(rot)
    rng.shuffle(out)
    return out + _sample_stratified_angles(rng, angles_sorted, k - m)


class PKSampler(Sampler):
    """
    Moi batch gom P nguoi x K video/nguoi (batch_size = P * K).
    Dam bao trong batch luon co cac cap cung nguoi (positive) va khac nguoi (negative)
    de tinh Triplet Loss. Neu conds != None (pk_balanced=True), lay mau can bang
    giua cac dieu kien (nm/bg/cl) de moi batch luon co cap kho nm-cl.
    Neu view_mode != "none" va angles != None: ep lay mau da goc nhin
    ("diverse": trai deu cho tung nguoi; "shared": dung chung tap goc cho ca batch).
    """

    def __init__(self, labels, batch_size, k=4, seed=1, conds=None,
                 angles=None, view_mode="none"):
        assert batch_size % k == 0, f"batch_size ({batch_size}) phai chia het cho pk_k ({k})"
        assert view_mode in ("none", "diverse", "shared")
        self.p = batch_size // k
        self.k = k
        self.seed = seed
        self.epoch = 0
        self.view_mode = view_mode
        self.by_label = defaultdict(list)
        self.by_label_cond = defaultdict(lambda: defaultdict(list))
        self.by_label_ang = defaultdict(lambda: defaultdict(list))
        self.by_label_ang_cond = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for idx, y in enumerate(labels):
            yi = int(y)
            self.by_label[yi].append(idx)
            c_val = str(conds[idx]) if conds is not None else None
            if c_val is not None:
                self.by_label_cond[yi][c_val].append(idx)
            if angles is not None:
                ai = int(angles[idx])
                self.by_label_ang[yi][ai].append(idx)
                if c_val is not None:
                    self.by_label_ang_cond[yi][ai][c_val].append(idx)
        self.balanced = conds is not None and len({str(c) for c in conds}) > 1
        self.use_views = view_mode != "none" and angles is not None and len({int(a) for a in angles}) > 1
        if self.use_views:
            self.all_angles = sorted({int(a) for a in angles})
            self.avail_angles = {y: sorted(amap.keys()) for y, amap in self.by_label_ang.items()}
            self.cond_keys = ({y: sorted(cmap.keys()) for y, cmap in self.by_label_cond.items()}
                              if self.balanced else {})
        assert len(self.by_label) >= self.p, "So lop train it hon P nguoi moi batch"
        self.num_batches = len(labels) // batch_size

    def __len__(self):
        return self.num_batches

    def _pop_bucket(self, pools, src_list, rng):
        if not pools:
            pools.extend(src_list)
            rng.shuffle(pools)
        return pools.pop()

    def _pop_view_sample(self, y, target_ang, target_cond, rng,
                         ang_pools, ang_cond_pools, label_pools):
        if self.balanced and target_cond is not None:
            # 1. Dung (goc, dieu kien)
            if target_ang in self.by_label_ang_cond[y] and target_cond in self.by_label_ang_cond[y][target_ang]:
                return self._pop_bucket(ang_cond_pools[y][target_ang][target_cond],
                                        self.by_label_ang_cond[y][target_ang][target_cond], rng)
            # 2. Dung goc, khac dieu kien
            if target_ang in self.by_label_ang[y]:
                cands = list(self.by_label_ang_cond[y][target_ang].keys())
                rng.shuffle(cands)
                return self._pop_bucket(ang_cond_pools[y][target_ang][cands[0]],
                                        self.by_label_ang_cond[y][target_ang][cands[0]], rng)
            # 3. Goc gan nhat (uu tien dung dieu kien truoc)
            near = sorted(self.avail_angles[y], key=lambda a: (abs(a - target_ang), rng.random()))
            for a in near:
                if target_cond in self.by_label_ang_cond[y][a]:
                    return self._pop_bucket(ang_cond_pools[y][a][target_cond],
                                            self.by_label_ang_cond[y][a][target_cond], rng)
            for a in near:
                cands = list(self.by_label_ang_cond[y][a].keys())
                if cands:
                    rng.shuffle(cands)
                    return self._pop_bucket(ang_cond_pools[y][a][cands[0]],
                                            self.by_label_ang_cond[y][a][cands[0]], rng)
        else:
            if target_ang in self.by_label_ang[y]:
                return self._pop_bucket(ang_pools[y][target_ang], self.by_label_ang[y][target_ang], rng)
            near = sorted(self.avail_angles[y], key=lambda a: (abs(a - target_ang), rng.random()))
            for a in near:
                return self._pop_bucket(ang_pools[y][a], self.by_label_ang[y][a], rng)
        return self._pop_bucket(label_pools[y], self.by_label[y], rng)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        self.epoch += 1
        classes = list(self.by_label.keys())

        if self.use_views:
            ang_pools = defaultdict(lambda: defaultdict(list))
            ang_cond_pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            label_pools = defaultdict(list)
            for _ in range(self.num_batches):
                chosen = rng.sample(classes, self.p)
                shared_angs = (_sample_stratified_angles(rng, self.all_angles, self.k)
                               if self.view_mode == "shared" else None)
                batch = []
                for y in chosen:
                    angs = (shared_angs if shared_angs is not None
                            else _sample_stratified_angles(rng, self.avail_angles[y], self.k))
                    if self.balanced:
                        cs = list(self.cond_keys[y])
                        rng.shuffle(cs)
                    for j, a_t in enumerate(angs):
                        c_t = cs[j % len(cs)] if self.balanced else None
                        batch.append(self._pop_view_sample(
                            y, a_t, c_t, rng, ang_pools, ang_cond_pools, label_pools))
                yield batch
            return

        if not self.balanced:
            pools = {}
            for y, idxs in self.by_label.items():
                buf = list(idxs)
                rng.shuffle(buf)
                pools[y] = buf
            for _ in range(self.num_batches):
                chosen = rng.sample(classes, self.p)
                batch = []
                for y in chosen:
                    while len(pools[y]) < self.k:
                        buf = list(self.by_label[y])
                        rng.shuffle(buf)
                        pools[y].extend(buf)
                    batch.extend(pools[y][:self.k])
                    del pools[y][:self.k]
                yield batch
            return

        cond_pools = {}
        cond_keys = {}
        for y, cmap in self.by_label_cond.items():
            cond_pools[y] = {}
            cond_keys[y] = sorted(cmap.keys())
            for c, idxs in cmap.items():
                buf = list(idxs)
                rng.shuffle(buf)
                cond_pools[y][c] = buf

        for _ in range(self.num_batches):
            chosen = rng.sample(classes, self.p)
            batch = []
            for y in chosen:
                cs = list(cond_keys[y])
                rng.shuffle(cs)
                # Uu tien lay du moi dieu kien (nm, bg, cl) truoc, phan du lay ngau nhien
                for j in range(self.k):
                    c = cs[j % len(cs)]
                    if not cond_pools[y][c]:
                        buf = list(self.by_label_cond[y][c])
                        rng.shuffle(buf)
                        cond_pools[y][c] = buf
                    batch.append(cond_pools[y][c].pop())
            yield batch


def batch_hard_triplet_loss(emb, y, margin=0.2, ang=None, cross_view=False, sv_neg_weight=0.0):
    """
    Batch-Hard Triplet Loss tren khoang cach Cosine: d(u, v) = 1 - cos(u, v).
    Voi moi anchor i:
        hard_pos = max_{j: y_j == y_i} d(i, j)
        hard_neg = min_{k: y_k != y_i} d(i, k)
        loss_i   = relu(hard_pos - hard_neg + margin)
    Neu cross_view=True va ang != None:
        - Uu tien tinh hard_pos tren cac cap cung nguoi NHUNG KHAC GOC (fallback neu khong co).
        - Neu sv_neg_weight > 0: cong them term ep hard_neg CUNG GOC (ang_k == ang_i).
    """
    with torch.amp.autocast("cuda", enabled=False):
        z = F.normalize(emb.float(), p=2, dim=1)
        dist = (1.0 - z @ z.T).clamp(min=0.0)
        eye = torch.eye(y.size(0), dtype=torch.bool, device=y.device)
        same = y.unsqueeze(0) == y.unsqueeze(1)
        pos_mask = same & ~eye
        neg_mask = ~same

        if not pos_mask.any(dim=1).all() or not neg_mask.any(dim=1).all():
            return z.new_tensor(0.0)

        if cross_view and ang is not None:
            cv_pos = pos_mask & (ang.unsqueeze(0) != ang.unsqueeze(1))
            has_cv = cv_pos.any(dim=1)
            eff_pos = torch.where(has_cv.unsqueeze(1), cv_pos, pos_mask)
        else:
            eff_pos = pos_mask

        # Hardest positive: gan -inf cho cac vi tri khong phai positive
        hard_pos = dist.masked_fill(~eff_pos, -1e9).max(dim=1).values

        # Hardest negative: gan +inf cho cac vi tri cung lop
        hard_neg = dist.masked_fill(~neg_mask, 1e9).min(dim=1).values
        loss_global = F.relu(hard_pos - hard_neg + margin).mean()

        if cross_view and sv_neg_weight > 0.0 and ang is not None:
            sv_neg = neg_mask & (ang.unsqueeze(0) == ang.unsqueeze(1))
            has_sv = sv_neg.any(dim=1)
            if has_sv.any():
                hard_sv_neg = dist.masked_fill(~sv_neg, 1e9).min(dim=1).values
                loss_sv = F.relu(hard_pos - hard_sv_neg + margin)[has_sv].mean()
                return (loss_global + sv_neg_weight * loss_sv) / (1.0 + sv_neg_weight)

        return loss_global


def batch_all_triplet_loss(emb, y, margin=0.2, ang=None, cross_view=False, sv_neg_weight=0.0):
    """
    OpenGait Active-Nonzero Batch-All Triplet Loss tren khoang cach Cosine:
    Tinh trung binh tren tat ca cac bo ba (a, p, n) con vi pham margin (> 0).
    Ho tro loc positive khac goc (cross_view) va tang trong so negative cung goc (sv_neg_weight).
    """
    with torch.amp.autocast("cuda", enabled=False):
        z = F.normalize(emb.float(), p=2, dim=1)
        dist = (1.0 - z @ z.T).clamp(min=0.0)
        eye = torch.eye(y.size(0), dtype=torch.bool, device=y.device)
        same = y.unsqueeze(0) == y.unsqueeze(1)
        pos_mask = same & ~eye
        neg_mask = ~same

        if not pos_mask.any() or not neg_mask.any():
            return z.new_tensor(0.0)

        if cross_view and ang is not None:
            cv_pos = pos_mask & (ang.unsqueeze(0) != ang.unsqueeze(1))
            has_cv = cv_pos.any(dim=1)
            eff_pos = torch.where(has_cv.unsqueeze(1), cv_pos, pos_mask)
        else:
            eff_pos = pos_mask

        diff = dist.unsqueeze(2) - dist.unsqueeze(1) + margin
        valid = eff_pos.unsqueeze(2) & neg_mask.unsqueeze(1)
        if cross_view and sv_neg_weight > 0.0 and ang is not None:
            sv_neg = neg_mask & (ang.unsqueeze(0) == ang.unsqueeze(1))
            w = 1.0 + sv_neg_weight * sv_neg.unsqueeze(1).float()
            losses = F.relu(diff) * valid.float() * w
            nonzero = ((losses > 1e-6).float() * w).sum().clamp(min=1.0)
            return losses.sum() / nonzero

        losses = F.relu(diff) * valid.float()
        nonzero = (losses > 1e-6).float().sum().clamp(min=1.0)
        return losses.sum() / nonzero


def compute_metric_loss_parts(feat_pre, y, args, ang=None):
    """
    Vectorized Part-Wise Metric Loss tren feat_pre (B, P, D) dung torch.bmm.
    Khop toan hoc voi trung binh batch_hard_triplet_loss / batch_all_triplet_loss
    tren tung dai ngang p=0..P-1, nhung nhanh hon dang ke va dung chung mask 1 lan.
    """
    if args.metric_loss == "supcon":
        return torch.stack([supcon_loss(feat_pre[:, p], y) for p in range(feat_pre.size(1))]).mean()

    B, P, _ = feat_pre.shape
    margin = float(args.triplet_margin)
    cv = bool(getattr(args, "cross_view_triplet", False))
    sv_w = float(getattr(args, "same_view_neg_weight", 0.0)) if cv else 0.0

    with torch.amp.autocast("cuda", enabled=False):
        z = F.normalize(feat_pre.transpose(0, 1).float(), p=2, dim=-1)  # (P, B, D)
        dist = (1.0 - torch.bmm(z, z.transpose(1, 2))).clamp(min=0.0)  # (P, B, B)

        eye = torch.eye(B, dtype=torch.bool, device=y.device)
        same = y.unsqueeze(0) == y.unsqueeze(1)
        pos_mask = same & ~eye
        neg_mask = ~same

        if cv and ang is not None:
            cv_pos = pos_mask & (ang.unsqueeze(0) != ang.unsqueeze(1))
            has_cv = cv_pos.any(dim=1)
            eff_pos = torch.where(has_cv.unsqueeze(1), cv_pos, pos_mask)
            sv_neg = (neg_mask & (ang.unsqueeze(0) == ang.unsqueeze(1))) if sv_w > 0.0 else None
        else:
            eff_pos = pos_mask
            sv_neg = None

        if args.metric_loss == "triplet_all":
            if not pos_mask.any() or not neg_mask.any():
                return z.new_tensor(0.0)
            valid = (eff_pos.unsqueeze(2) & neg_mask.unsqueeze(1)).unsqueeze(0)  # (1, B, B, B)
            if sv_neg is not None:
                w = (1.0 + sv_w * sv_neg.unsqueeze(1).float()).unsqueeze(0)      # (1, B, 1, B)
                valid_w = valid.float() * w
            else:
                w = None
                valid_w = valid.float()
            chunk_p = P if B <= 48 else (4 if B <= 96 else 2)
            part_losses = []
            for p0 in range(0, P, chunk_p):
                dc = dist[p0:p0 + chunk_p]                                       # (C, B, B)
                diff = dc.unsqueeze(3) - dc.unsqueeze(2) + margin                # (C, B, B, B)
                losses = F.relu(diff) * valid_w
                if w is not None:
                    nonzero = ((losses > 1e-6).float() * w).sum(dim=(1, 2, 3)).clamp(min=1.0)
                else:
                    nonzero = (losses > 1e-6).float().sum(dim=(1, 2, 3)).clamp(min=1.0)
                part_losses.append(losses.sum(dim=(1, 2, 3)) / nonzero)
            return torch.cat(part_losses, dim=0).mean()

        # Batch-Hard Triplet (vectorized across all P parts)
        if not pos_mask.any(dim=1).all() or not neg_mask.any(dim=1).all():
            return z.new_tensor(0.0)
        hard_pos = dist.masked_fill(~eff_pos.unsqueeze(0), -1e9).max(dim=2).values  # (P, B)
        hard_neg = dist.masked_fill(~neg_mask.unsqueeze(0), 1e9).min(dim=2).values  # (P, B)
        loss_global = F.relu(hard_pos - hard_neg + margin).mean(dim=1)              # (P,)
        if sv_neg is not None:
            has_sv = sv_neg.any(dim=1)
            if has_sv.any():
                hard_sv_neg = dist.masked_fill(~sv_neg.unsqueeze(0), 1e9).min(dim=2).values
                loss_sv = F.relu(hard_pos - hard_sv_neg + margin)[:, has_sv].mean(dim=1)
                return ((loss_global + sv_w * loss_sv) / (1.0 + sv_w)).mean()
        return loss_global.mean()


class ViewAwareXBM:
    """
    View-Aware Cross-Batch Memory (Wang et al., CVPR 2020 + view tags).
    Ring buffer detached (emb, label, angle) de mo rong P_eff cho cross-view triplet / RTM
    ma khong ton them VRAM batch size.
    """

    def __init__(self, max_size, feat_dim, device):
        self.max_size = int(max_size)
        self.feat_dim = int(feat_dim)
        self.device = device
        self.feats = torch.zeros(self.max_size, self.feat_dim, dtype=torch.float32, device=device)
        self.labels = torch.full((self.max_size,), -1, dtype=torch.long, device=device)
        self.angles = torch.full((self.max_size,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def enqueue(self, emb, y, ang=None):
        if self.max_size <= 0 or emb.size(0) == 0:
            return
        z = F.normalize(emb.detach().float(), p=2, dim=1)
        B = z.size(0)
        if B >= self.max_size:
            self.feats.copy_(z[-self.max_size:])
            self.labels.copy_(y.detach().long()[-self.max_size:])
            if ang is not None:
                self.angles.copy_(ang.detach().long()[-self.max_size:])
            else:
                self.angles.fill_(-1)
            self.ptr = 0
            self.size = self.max_size
            return
        end = self.ptr + B
        if end <= self.max_size:
            self.feats[self.ptr:end] = z
            self.labels[self.ptr:end] = y.detach().long()
            if ang is not None:
                self.angles[self.ptr:end] = ang.detach().long()
            else:
                self.angles[self.ptr:end] = -1
        else:
            first = self.max_size - self.ptr
            rem = B - first
            self.feats[self.ptr:] = z[:first]
            self.feats[:rem] = z[first:]
            self.labels[self.ptr:] = y.detach().long()[:first]
            self.labels[:rem] = y.detach().long()[first:]
            if ang is not None:
                ad = ang.detach().long()
                self.angles[self.ptr:] = ad[:first]
                self.angles[:rem] = ad[first:]
            else:
                self.angles[self.ptr:] = -1
                self.angles[:rem] = -1
        self.ptr = end % self.max_size
        self.size = min(self.max_size, self.size + B)

    def get(self):
        if self.size <= 0:
            return None
        return (self.feats[:self.size], self.labels[:self.size], self.angles[:self.size])


class CanonicalNMAligner:
    """
    Canonical NM->CL/BG Prototype Alignment:
    Duy tri EMA prototype L2-normalized cho tung ID CHI TU MAU NM (chuan),
    va keo cac mau non-NM (BG/CL) ve gan tam NM cua cung ID.
    """

    def __init__(self, num_classes, feat_dim, momentum=0.9, device="cpu"):
        self.num_classes = int(num_classes)
        self.momentum = float(momentum)
        self.protos = torch.zeros(self.num_classes, int(feat_dim), dtype=torch.float32, device=device)
        self.initialized = torch.zeros(self.num_classes, dtype=torch.bool, device=device)

    @torch.no_grad()
    def update(self, emb, y, is_nm):
        if is_nm is None:
            return
        mask = is_nm.bool()
        if not mask.any():
            return
        z_nm = F.normalize(emb.detach().float()[mask], p=2, dim=1)
        y_nm = y.detach().long()[mask]
        for cid in y_nm.unique():
            c = int(cid.item())
            if c < 0 or c >= self.num_classes:
                continue
            mean_v = F.normalize(z_nm[y_nm == cid].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
            if not self.initialized[c]:
                self.protos[c].copy_(mean_v)
                self.initialized[c] = True
            else:
                blended = self.momentum * self.protos[c] + (1.0 - self.momentum) * mean_v
                self.protos[c].copy_(F.normalize(blended.unsqueeze(0), p=2, dim=1).squeeze(0))

    def loss(self, emb, y, is_nm):
        if is_nm is None:
            return emb.new_tensor(0.0, dtype=torch.float32)
        valid_cls = (y >= 0) & (y < self.num_classes)
        non_nm = (~is_nm.bool()) & valid_cls
        if not non_nm.any():
            return emb.new_tensor(0.0, dtype=torch.float32)
        y_sub = y[non_nm]
        has_p = self.initialized[y_sub]
        if not has_p.any():
            return emb.new_tensor(0.0, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=False):
            z = F.normalize(emb.float()[non_nm][has_p], p=2, dim=1)
            p = self.protos[y_sub[has_p]].detach()
            return (1.0 - (z * p).sum(dim=1)).mean()


class QualityMarginTracker:
    """
    QAGait Quality-Adaptive Margin (AAAI 2024):
    Uoc luong chat luong mau bang chuan L2 feature norm (running EMA mu_p, sigma_p)
    de co gian bien do goc ArcFace/SubArc dong theo tung mau.
    """

    def __init__(self, momentum=0.05):
        self.momentum = float(momentum)
        self.mu = None
        self.var = None

    @torch.no_grad()
    def _update(self, norms):
        bm = norms.mean().item()
        bv = norms.var(unbiased=False).item() if norms.numel() > 1 else 1.0
        if self.mu is None:
            self.mu = bm
            self.var = max(bv, 1e-4)
        else:
            m = self.momentum
            self.mu = (1.0 - m) * self.mu + m * bm
            self.var = max((1.0 - m) * self.var + m * bv, 1e-4)

    def margins(self, emb, base_m, h=0.333, update_stats=True):
        with torch.no_grad():
            norms = emb.detach().float().norm(p=2, dim=1)
            if update_stats or self.mu is None:
                self._update(norms)
            sigma = math.sqrt(self.var)
            q = ((norms - self.mu) / (max(float(h), 1e-3) * sigma + 1e-6)).clamp(-1.0, 1.0)
            return (float(base_m) * (1.0 + 0.5 * q)).clamp(min=0.0)


class SWADAccumulator:
    """
    Stochastic Weight Averaging Densely (Cha et al., NeurIPS 2021).
    Tich luy trung binh trong so tren CPU float32 trong vung phang val (convergence valley).
    """

    def __init__(self, start_epoch=0, patience=6, step_freq=10):
        self.start_epoch = int(start_epoch)
        self.patience = int(patience)
        self.step_freq = max(1, int(step_freq))
        self.best_val = -1e9
        self.stale_epochs = 0
        self.closed = False
        self.step_counter = 0
        # Snapshot dang tich luy hien tai
        self.cur_sum = None
        self.cur_n = 0
        # Snapshot tot nhat (dong bang tai dinh valley truoc khi overfit)
        self.best_sum = None
        self.best_n = 0
        self.best_val_epoch = 0

    def _accumulate(self, model):
        sd = model.state_dict()
        if self.cur_sum is None:
            self.cur_sum = {
                k: v.detach().float().cpu().clone()
                for k, v in sd.items() if v.dtype.is_floating_point
            }
            self.cur_n = 1
        else:
            for k, v in sd.items():
                if v.dtype.is_floating_point:
                    self.cur_sum[k].add_(v.detach().float().cpu())
            self.cur_n += 1

    def on_step(self, model, epoch):
        if self.closed or epoch < self.start_epoch:
            return
        self.step_counter += 1
        if self.step_counter % self.step_freq == 0:
            self._accumulate(model)

    def on_val(self, model, epoch, val_score):
        if self.closed or epoch < self.start_epoch:
            return
        # Bao dam it nhat 1 lan snapshot o cuoi moi epoch trong vung active
        if self.cur_n == 0:
            self._accumulate(model)
        if val_score > self.best_val:
            self.best_val = float(val_score)
            self.best_val_epoch = int(epoch)
            self.stale_epochs = 0
            self.best_sum = {k: v.clone() for k, v in self.cur_sum.items()}
            self.best_n = self.cur_n
        else:
            self.stale_epochs += 1
            if self.stale_epochs >= self.patience:
                self.closed = True

    def has_average(self):
        return (self.best_n > 0) or (self.cur_n > 0)

    def get_averaged_state(self, template_state):
        src_sum = self.best_sum if self.best_n > 0 else self.cur_sum
        src_n = self.best_n if self.best_n > 0 else self.cur_n
        out = {}
        for k, v in template_state.items():
            if k in src_sum:
                out[k] = (src_sum[k] / float(src_n)).to(dtype=v.dtype, device=v.device)
            else:
                out[k] = v.clone()
        return out


@torch.no_grad()
def recompute_bn_stats(model, loader, device, max_batches=200):
    """Tinh lai chinh xac running_mean/var cho moi BatchNorm bang cumulative moving average."""
    bns = []
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            bns.append((m, m.momentum))
            m.reset_running_stats()
            m.momentum = None
    if not bns:
        return
    was_training = model.training
    model.train()
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        x = to_float_input(batch[0], device)
        model(x)
    for m, mom in bns:
        m.momentum = mom
    if not was_training:
        model.eval()


def compute_rtm_loss(emb, y, ang=None, bank=None, beta=10.0):
    """
    Re-weighting / Tail Margin Imposter Loss (lay cam hung tu Open-Set Biometrics RTM, ECCV 2024):
    Tap trung phat duoi tren cua cac negative kho nhat (uu tien cung goc nhin) qua softmax(beta * sim).
    """
    with torch.amp.autocast("cuda", enabled=False):
        z_q = F.normalize(emb.float(), p=2, dim=1)
        if bank is not None:
            zb, yb, ab = bank
            z_all = torch.cat([z_q, zb], dim=0)
            y_all = torch.cat([y, yb], dim=0)
            ang_all = torch.cat([ang, ab], dim=0) if (ang is not None and ab is not None) else None
        else:
            z_all, y_all, ang_all = z_q, y, ang
        sim = z_q @ z_all.T
        neg_mask = y.unsqueeze(1) != y_all.unsqueeze(0)
        if ang is not None and ang_all is not None:
            sv_neg = neg_mask & (ang.unsqueeze(1) == ang_all.unsqueeze(0))
            has_sv = sv_neg.any(dim=1)
            eff_neg = torch.where(has_sv.unsqueeze(1), sv_neg, neg_mask)
        else:
            eff_neg = neg_mask
        has_any = eff_neg.any(dim=1)
        if not has_any.any():
            return z_q.new_tensor(0.0)
        logits = (float(beta) * sim).masked_fill(~eff_neg, -1e4)
        w = torch.softmax(logits, dim=1) * eff_neg.float()
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return (w * sim).sum(dim=1)[has_any].mean()


def compute_opl_loss(emb, y, gamma=0.5):
    """Orthogonal Projection Loss (Ranasinghe et al., ICCV 2021)."""
    with torch.amp.autocast("cuda", enabled=False):
        z = F.normalize(emb.float(), p=2, dim=1)
        sim = z @ z.T
        eye = torch.eye(y.size(0), dtype=torch.bool, device=y.device)
        same = y.unsqueeze(0) == y.unsqueeze(1)
        pos_mask = same & ~eye
        neg_mask = ~same
        s_pos = sim[pos_mask].mean() if pos_mask.any() else z.new_tensor(1.0)
        d_neg = sim[neg_mask].abs().mean() if neg_mask.any() else z.new_tensor(0.0)
        return (1.0 - s_pos) + float(gamma) * d_neg


def compute_koleo_loss(emb, y, eps=1e-4):
    """Class-aware KoLeo Regularizer (DINOv2, TMLR 2024): day khoang cach toi mau khac ID gan nhat."""
    with torch.amp.autocast("cuda", enabled=False):
        z = F.normalize(emb.float(), p=2, dim=1)
        d = torch.cdist(z, z, p=2)
        same = y.unsqueeze(0) == y.unsqueeze(1)
        neg_mask = ~same
        has_neg = neg_mask.any(dim=1)
        if not has_neg.any():
            return z.new_tensor(0.0)
        d_min = d.masked_fill(same, 1e9).min(dim=1).values[has_neg]
        return -torch.log(d_min + float(eps)).mean()


def _triplet_with_bank(emb, y, margin, ang, cross_view, sv_neg_weight, bank, mode="triplet"):
    with torch.amp.autocast("cuda", enabled=False):
        z_q = F.normalize(emb.float(), p=2, dim=1)
        zb, yb, ab = bank
        B = z_q.size(0)
        z_all = torch.cat([z_q, zb], dim=0)
        y_all = torch.cat([y, yb], dim=0)
        ang_all = torch.cat([ang, ab], dim=0) if (ang is not None and ab is not None) else None
        G = z_all.size(0)

        dist = (1.0 - z_q @ z_all.T).clamp(min=0.0)  # (B, G)
        self_mask = torch.zeros(B, G, dtype=torch.bool, device=y.device)
        self_mask[:, :B] = torch.eye(B, dtype=torch.bool, device=y.device)
        same = y.unsqueeze(1) == y_all.unsqueeze(0)
        pos_mask = same & ~self_mask
        neg_mask = ~same

        if not pos_mask.any(dim=1).all() or not neg_mask.any(dim=1).all():
            return z_q.new_tensor(0.0)

        if cross_view and ang is not None and ang_all is not None:
            cv_pos = pos_mask & (ang.unsqueeze(1) != ang_all.unsqueeze(0))
            has_cv = cv_pos.any(dim=1)
            eff_pos = torch.where(has_cv.unsqueeze(1), cv_pos, pos_mask)
            sv_neg = (neg_mask & (ang.unsqueeze(1) == ang_all.unsqueeze(0))) if sv_neg_weight > 0.0 else None
        else:
            eff_pos = pos_mask
            sv_neg = None

        if mode == "triplet_all":
            chunk_b = 8 if G > 512 else 16
            loss_num = z_q.new_tensor(0.0)
            loss_den = z_q.new_tensor(0.0)
            for i0 in range(0, B, chunk_b):
                i1 = min(B, i0 + chunk_b)
                dc = dist[i0:i1]                              # (C, G)
                ep = eff_pos[i0:i1]                           # (C, G)
                nm = neg_mask[i0:i1]                          # (C, G)
                diff = dc.unsqueeze(2) - dc.unsqueeze(1) + margin  # (C, G, G)
                valid = ep.unsqueeze(2) & nm.unsqueeze(1)
                if sv_neg is not None:
                    w = 1.0 + sv_neg_weight * sv_neg[i0:i1].unsqueeze(1).float()
                    losses = F.relu(diff) * valid.float() * w
                    loss_num = loss_num + losses.sum()
                    loss_den = loss_den + ((losses > 1e-6).float() * w).sum()
                else:
                    losses = F.relu(diff) * valid.float()
                    loss_num = loss_num + losses.sum()
                    loss_den = loss_den + (losses > 1e-6).float().sum()
            return loss_num / loss_den.clamp(min=1.0)

        hard_pos = dist.masked_fill(~eff_pos, -1e9).max(dim=1).values
        hard_neg = dist.masked_fill(~neg_mask, 1e9).min(dim=1).values
        loss_global = F.relu(hard_pos - hard_neg + margin).mean()
        if sv_neg is not None:
            has_sv = sv_neg.any(dim=1)
            if has_sv.any():
                hard_sv_neg = dist.masked_fill(~sv_neg, 1e9).min(dim=1).values
                loss_sv = F.relu(hard_pos - hard_sv_neg + margin)[has_sv].mean()
                return (loss_global + sv_neg_weight * loss_sv) / (1.0 + sv_neg_weight)
        return loss_global


def compute_metric_loss(emb, y, args, ang=None, bank=None):
    if args.metric_loss == "supcon":
        return supcon_loss(emb, y)
    cv = bool(getattr(args, "cross_view_triplet", False))
    sv_w = float(getattr(args, "same_view_neg_weight", 0.0)) if cv else 0.0
    if bank is not None:
        return _triplet_with_bank(emb, y, args.triplet_margin, ang, cv, sv_w, bank, mode=args.metric_loss)
    if args.metric_loss == "triplet_all":
        return batch_all_triplet_loss(emb, y, margin=args.triplet_margin,
                                      ang=ang, cross_view=cv, sv_neg_weight=sv_w)
    return batch_hard_triplet_loss(emb, y, margin=args.triplet_margin,
                                   ang=ang, cross_view=cv, sv_neg_weight=sv_w)


def supcon_loss(emb, y, temperature=0.1):
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020) tren Cosine similarity.
    Keo TAT CA cac mau cung nguoi (positive) trong batch lai gan nhau,
    dong thoi day tat ca cac mau khac nguoi (negative) ra xa.
    """
    with torch.amp.autocast("cuda", enabled=False):
        z = F.normalize(emb.float(), p=2, dim=1)
        sim = (z @ z.T) / temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        eye = torch.eye(y.size(0), dtype=torch.bool, device=y.device)
        same = y.unsqueeze(0) == y.unsqueeze(1)
        pos_mask = same & ~eye

        if not pos_mask.any(dim=1).all():
            return z.new_tensor(0.0)

        exp_sim = torch.exp(sim).masked_fill(eye, 0.0)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
        mean_log_prob_pos = log_prob.masked_fill(~pos_mask, 0.0).sum(dim=1) / pos_mask.sum(dim=1)
        return -mean_log_prob_pos.mean()


def arcface_logits(emb, weight, y, s=30.0, m=0.35, k=1, return_clean=False, margin_override=None):
    """
    ArcFace / Sub-Center ArcFace (Deng et al., CVPR 2019 / 2020).
    Ho tro margin_override (tensor shape (B,)) cho QAGait QACE dynamic margin.
    """
    with torch.amp.autocast("cuda", enabled=False):
        x_norm = F.normalize(emb.float(), p=2, dim=1)
        w_norm = F.normalize(weight.float(), p=2, dim=1)
        cosine = F.linear(x_norm, w_norm)
        if k > 1:
            cosine = cosine.view(emb.size(0), -1, k).max(dim=2).values
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        clean_logits = cosine * s

        if margin_override is None and m == 0.0:
            return (clean_logits, clean_logits) if return_clean else clean_logits

        if margin_override is not None:
            m_vec = margin_override.float().view(-1, 1).clamp(min=0.0, max=1.5)
            cos_m = torch.cos(m_vec)
            sin_m = torch.sin(m_vec)
            th = torch.cos(math.pi - m_vec)
            mm = torch.sin(math.pi - m_vec) * m_vec
        else:
            cos_m = math.cos(m)
            sin_m = math.sin(m)
            th = math.cos(math.pi - m)
            mm = math.sin(math.pi - m) * m

        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-12))
        phi = cosine * cos_m - sine * sin_m
        phi = torch.where(cosine > th, phi, cosine - mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, y.view(-1, 1).long(), 1.0)
        logits = ((one_hot * phi) + ((1.0 - one_hot) * cosine)) * s
        return (logits, clean_logits) if return_clean else logits


class ModelEMA:
    """
    Exponential Moving Average (EMA) cua trong so mo hinh.
    Lam muot quy dao cap nhat o day cuc tieu (dac biet hieu qua voi Sophia va SAM).
    """

    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.num_updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.backup = {}

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v)

    @torch.no_grad()
    def apply_shadow(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    @torch.no_grad()
    def restore(self, model):
        if self.backup:
            model.load_state_dict(self.backup, strict=True)
            self.backup = {}


def incremental_loss(model, x, y, label_smoothing=0.0,
                     arcface=False, arcface_s=30.0, arcface_m=0.35, arcface_k=1):
    """
    Loss tai moi buoc thoi gian t=1..T voi trong so w_t = t^2 (chuan hoa tong = 1).
    Tra ve (loss, logits cua buoc cuoi de tinh accuracy, emb).
    """
    if arcface:
        f = model.step_features(x)
        B, T, D = f.shape
        f_bn = F.batch_norm(
            f.reshape(B * T, D), None, None, model.bn.weight, model.bn.bias,
            training=True, eps=model.bn.eps
        )
        y_rep = y.repeat_interleave(T)
        steps_flat, clean_flat = arcface_logits(
            f_bn, model.head.weight, y_rep,
            s=arcface_s, m=arcface_m, k=arcface_k, return_clean=True
        )
        C = steps_flat.size(1)
        steps = steps_flat.view(B, T, C)
        clean_steps = clean_flat.view(B, T, C)
        pooled = f[:, -1] if model.pool == "last" else f.mean(dim=1)
        emb = model.bn(pooled)
    else:
        steps, emb = model.forward_steps(x, return_embed=True)  # (B, T, C), (B, D)
        clean_steps = steps
        B, T, C = steps.shape
        y_rep = y.repeat_interleave(T)
        steps_flat = steps.reshape(B * T, C)

    w = torch.arange(1, T + 1, device=x.device, dtype=torch.float32) ** 2
    w = w / w.sum()
    ce = F.cross_entropy(steps_flat.float(), y_rep,
                         reduction="none", label_smoothing=label_smoothing).view(B, T)
    return (ce * w).sum(dim=1).mean(), clean_steps[:, -1], emb


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    """Gradient Reversal Layer (DANN): dao dau gradient khi truyen nguoc ve backbone."""
    return _GradReverse.apply(x, lambd)


def _apply_logit_norm(logits, tau):
    lf = logits.float()
    return lf / (lf.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6) * float(tau))


def get_backbone_module(model):
    """Tra ve submodule backbone de ho tro freeze / differential LR cho cac kien truc GEI."""
    if hasattr(model, "backbone"):
        return model.backbone
    if hasattr(model, "conv"):
        return model.conv
    return None


def set_backbone_requires_grad(model, req_grad: bool) -> int:
    """Dong bang hoac mo bang tham so backbone, tra ve so tensor da cap nhat."""
    bb = get_backbone_module(model)
    if bb is None:
        return 0
    count = 0
    for p in bb.parameters():
        p.requires_grad_(req_grad)
        count += 1
    return count


def load_pretrained_weights(model, ckpt_path: str, skip_bn: bool = False):
    """Nap trong so pretrained vao model, tu dong bo qua lop head lech so lop / mismatch shape."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    dst_state = model.state_dict()
    filtered = {}
    skipped_head = 0
    skipped_bn = 0
    skipped_mismatch = 0
    loaded_params = 0
    for k, v in src_state.items():
        if k.startswith("head.") or k.endswith(".part_head") or k.endswith(".part_bias") or ".part_head." in k:
            skipped_head += 1
            continue
        if skip_bn and (k.startswith("bn.") or k.startswith("part_neck.bn.")):
            skipped_bn += 1
            continue
        if k not in dst_state or v.shape != dst_state[k].shape:
            skipped_mismatch += 1
            continue
        filtered[k] = v
        loaded_params += v.numel()
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"Pretrained: loaded {len(filtered)} tensors ({loaded_params:,} params) tu {ckpt_path} | "
          f"skipped head={skipped_head}, bnneck={skipped_bn}, mismatch={skipped_mismatch} | "
          f"target_missing={len(missing)}, unexpected={len(unexpected)}")
    return {"loaded": len(filtered), "loaded_params": loaded_params,
            "skipped_head": skipped_head, "skipped_bn": skipped_bn,
            "skipped_mismatch": skipped_mismatch, "missing_keys": list(missing)}


def load_frozen_teachers(paths, device):
    """Nap danh sach teacher checkpoints da dong bang de chung cat Relational KD."""
    teachers = []
    for p in paths:
        ck = torch.load(p, map_location=device)
        a = ck["args"]
        hc = ck["num_classes"] * a.get("arcface_k", 1) if a.get("arcface") else ck["num_classes"]
        m = build_model(
            a["model"], hc, a["dropout"],
            pool=a.get("emb_pool", "mean"),
            feat_dim=a.get("feat_dim", None),
            lstm_layers=a.get("lstm_layers", 1),
        ).to(device)
        m.load_state_dict(ck["model"])
        m.eval()
        for param in m.parameters():
            param.requires_grad_(False)
        teachers.append((m, should_tta_flip(a)))
    return teachers


def compute_rkd_loss(student_emb, teacher_emb):
    """
    Relational Cosine Similarity Distillation (Park et al., CVPR 2019 adapted):
    Ep ma tran tuong dong cap (off-diagonal) cua Student khop voi Teacher/Ensemble
    (khong phu thuoc so chieu embedding giua Student va Teacher).
    """
    with torch.amp.autocast("cuda", enabled=False):
        zs = F.normalize(student_emb.float(), p=2, dim=1)
        zt = F.normalize(teacher_emb.detach().float(), p=2, dim=1)
        B = zs.size(0)
        if B < 2:
            return zs.new_tensor(0.0)
        mask = ~torch.eye(B, dtype=torch.bool, device=zs.device)
        s_sim = (zs @ zs.T)[mask]
        t_sim = (zt @ zt.T)[mask]
        return F.mse_loss(s_sim, t_sim)


def compute_batch_loss(model, x, y, criterion, args, active_arcface=None, cur_m=None,
                       ang=None, view_head=None, view_targets=None, grl_lambda=0.0,
                       bank=None, is_nm=None, canon_aligner=None, qace_tracker=None,
                       update_qace=True, teacher_emb=None):
    use_arcface = args.arcface if active_arcface is None else active_arcface
    m_val = (args.arcface_m if cur_m is None else cur_m) if use_arcface else 0.0
    ln_tau = float(getattr(args, "logit_norm_tau", 0.0))
    use_qace = bool(getattr(args, "qace", False)) and (qace_tracker is not None)
    qace_h = float(getattr(args, "qace_h", 0.333))
    qace_base_m = float(getattr(args, "qace_m", 0.0))
    eff_qace_m = qace_base_m if qace_base_m > 0.0 else m_val

    if hasattr(model, "forward_parts"):
        part_logits, feat_pre, feat_post = model.forward_parts(x)  # (B, P, C*K), (B, P, D), (B, P, D)
        B, P, _ = part_logits.shape
        out_lin_parts = part_logits
        if args.arcface and args.arcface_k > 1:
            out_lin_parts = out_lin_parts.view(B, P, -1, args.arcface_k).max(dim=-1).values
        lin_flat = out_lin_parts.reshape(B * P, -1).float()
        if ln_tau > 0.0 and not args.arcface:
            lin_flat = _apply_logit_norm(lin_flat, ln_tau)
        loss_lin = criterion(lin_flat, y.repeat_interleave(P))

        if args.arcface and (args.switch_arcface_acc > 0 or args.arcface_warmup > 0):
            if use_arcface and m_val > 0.0:
                arc_losses = [
                    criterion(arcface_logits(
                        feat_post[:, p], model.part_neck.part_head_weight(p), y,
                        s=args.arcface_s, m=m_val, k=args.arcface_k, return_clean=False,
                        margin_override=(qace_tracker.margins(feat_post[:, p], eff_qace_m, h=qace_h, update_stats=(update_qace and p == 0))
                                         if use_qace else None),
                    ), y)
                    for p in range(P)
                ]
                loss_arc = torch.stack(arc_losses).mean()
                prog = min(1.0, m_val / max(args.arcface_m, 1e-6))
                w_arc = args.arcface_weight * prog
                loss = (1.0 - w_arc) * loss_lin + w_arc * loss_arc
            else:
                loss = loss_lin
            out = out_lin_parts.mean(dim=1)
        elif use_arcface:
            arc_losses, clean_parts = [], []
            for p in range(P):
                m_ov = (qace_tracker.margins(feat_post[:, p], eff_qace_m, h=qace_h, update_stats=(update_qace and p == 0))
                        if (use_qace and eff_qace_m > 0.0) else None)
                la, ca = arcface_logits(
                    feat_post[:, p], model.part_neck.part_head_weight(p), y,
                    s=args.arcface_s, m=m_val, k=args.arcface_k, return_clean=True,
                    margin_override=m_ov,
                )
                arc_losses.append(criterion(la, y))
                clean_parts.append(ca)
            loss = torch.stack(arc_losses).mean()
            out = torch.stack(clean_parts, dim=1).mean(dim=1)
        else:
            loss = loss_lin
            out = out_lin_parts.mean(dim=1)

        emb = model.part_neck.embed_from_post(feat_post)
        if args.triplet_weight > 0:
            m_loss = compute_metric_loss_parts(feat_pre, y, args, ang=ang)
            loss = loss + args.triplet_weight * m_loss
        if getattr(args, "rtm_weight", 0.0) > 0.0:
            loss = loss + args.rtm_weight * compute_rtm_loss(emb, y, ang=ang, bank=bank, beta=args.rtm_beta)
        if getattr(args, "opl_weight", 0.0) > 0.0:
            loss = loss + args.opl_weight * compute_opl_loss(emb, y, gamma=args.opl_gamma)
        if getattr(args, "koleo_weight", 0.0) > 0.0:
            loss = loss + args.koleo_weight * compute_koleo_loss(emb, y)
        if getattr(args, "canon_weight", 0.0) > 0.0 and canon_aligner is not None and is_nm is not None:
            loss = loss + args.canon_weight * canon_aligner.loss(emb, y, is_nm)
        if view_head is not None and view_targets is not None and grl_lambda > 0.0:
            v_feat = grad_reverse(F.normalize(emb.float(), p=2, dim=1), grl_lambda)
            loss = loss + F.cross_entropy(view_head(v_feat).float(), view_targets)
        if teacher_emb is not None and getattr(args, "kd_weight", 0.0) > 0.0:
            loss = loss + float(args.kd_weight) * compute_rkd_loss(emb, teacher_emb)
        return loss, out, emb

    if args.incremental_loss:
        loss, out, emb = incremental_loss(
            model, x, y, args.label_smoothing,
            arcface=use_arcface, arcface_s=args.arcface_s,
            arcface_m=m_val, arcface_k=args.arcface_k,
        )
    elif args.arcface and (args.switch_arcface_acc > 0 or args.arcface_warmup > 0):
        out_lin, emb = model(x, return_embed=True)
        if args.arcface_k > 1:
            out_lin = out_lin.view(out_lin.size(0), -1, args.arcface_k).max(dim=2).values
        loss_lin = criterion(out_lin.float(), y)
        if use_arcface and m_val > 0.0:
            m_ov = (qace_tracker.margins(emb, eff_qace_m, h=qace_h, update_stats=update_qace)
                    if use_qace else None)
            logits_arc = arcface_logits(
                emb, model.head.weight, y,
                s=args.arcface_s, m=m_val, k=args.arcface_k, return_clean=False,
                margin_override=m_ov,
            )
            loss_arc = criterion(logits_arc, y)
            prog = min(1.0, m_val / max(args.arcface_m, 1e-6))
            w_arc = args.arcface_weight * prog
            loss = (1.0 - w_arc) * loss_lin + w_arc * loss_arc
        else:
            loss = loss_lin
        out = out_lin
    elif use_arcface:
        emb = model.embed(x)
        m_ov = (qace_tracker.margins(emb, eff_qace_m, h=qace_h, update_stats=update_qace)
                if (use_qace and eff_qace_m > 0.0) else None)
        logits, clean_out = arcface_logits(
            emb, model.head.weight, y,
            s=args.arcface_s, m=m_val, k=args.arcface_k, return_clean=True,
            margin_override=m_ov,
        )
        loss = criterion(logits, y)
        out = clean_out
    else:
        out, emb = model(x, return_embed=True)
        loss = criterion(_apply_logit_norm(out, ln_tau) if ln_tau > 0.0 else out.float(), y)
    if args.triplet_weight > 0:
        loss = loss + args.triplet_weight * compute_metric_loss(emb, y, args, ang=ang, bank=bank)
    if getattr(args, "rtm_weight", 0.0) > 0.0:
        loss = loss + args.rtm_weight * compute_rtm_loss(emb, y, ang=ang, bank=bank, beta=args.rtm_beta)
    if getattr(args, "opl_weight", 0.0) > 0.0:
        loss = loss + args.opl_weight * compute_opl_loss(emb, y, gamma=args.opl_gamma)
    if getattr(args, "koleo_weight", 0.0) > 0.0:
        loss = loss + args.koleo_weight * compute_koleo_loss(emb, y)
    if getattr(args, "canon_weight", 0.0) > 0.0 and canon_aligner is not None and is_nm is not None:
        loss = loss + args.canon_weight * canon_aligner.loss(emb, y, is_nm)
    if view_head is not None and view_targets is not None and grl_lambda > 0.0:
        v_feat = grad_reverse(F.normalize(emb.float(), p=2, dim=1), grl_lambda)
        loss = loss + F.cross_entropy(view_head(v_feat).float(), view_targets)
    if teacher_emb is not None and getattr(args, "kd_weight", 0.0) > 0.0:
        loss = loss + float(args.kd_weight) * compute_rkd_loss(emb, teacher_emb)
    return loss, out, emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["gei", "lstm", "mean", "geihpp", "meanhpp", "bilstmhpp",
                             "geipart", "gaitbase", "deepgaitp3d",
                             "fastset", "fastmt", "fastmtpart", "fastbilstm",
                             "fastpartattn", "fastgl", "fastres", "fastresmt", "fastresmtpart",
                             "fastresmtdy", "deepgaitl2", "deepgaitl2part", "deepgaitl3",
                             "deepgaitm", "deepgaitmpart"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=None, help="mac dinh: gei=128, lstm/mean=16")
    ap.add_argument("--dropout", type=float, default=None, help="mac dinh: gei=0.1, lstm/mean=0.3")
    ap.add_argument("--feat_dim", type=int, default=None,
                    help="so chieu embedding (mac dinh: gei=1024, lstm/mean=256; OUMVLP gei=2048)")
    ap.add_argument("--T", type=int, default=30, help="so frame moi chuoi (lstm/mean)")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--splits", default="data/splits_v2")
    ap.add_argument("--frames", default="data/npy/casiab_v2/frames.npy")
    ap.add_argument("--out_dir", default="outputs_v2")
    ap.add_argument("--log_dir", default="logs_v2")
    ap.add_argument("--overwrite", action="store_true")
    # ---- tuy chon moi (mac dinh tat) ----
    ap.add_argument("--tag", default="", help="hau to ten run (chu va so), vd v1, v2")
    ap.add_argument("--clip_grad", type=float, default=0.0)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_epochs", type=float, default=0.0)
    ap.add_argument("--incremental_loss", action="store_true")
    ap.add_argument("--emb_pool", default="mean", choices=["mean", "last"])
    ap.add_argument("--eval_sample", default="center", choices=["center", "linspace"],
                    help="cach lay T frame khi val/test (center: T frame lien tuc o giua video)")
    ap.add_argument("--triplet_weight", type=float, default=0.0,
                    help="trong so Batch-Hard Cosine Triplet Loss (>0 se bat PKSampler)")
    ap.add_argument("--triplet_margin", type=float, default=0.2)
    ap.add_argument("--pk_k", type=int, default=4,
                    help="so mau moi nguoi trong 1 batch khi triplet_weight > 0")
    ap.add_argument("--pk_balanced", action="store_true",
                    help="can bang dieu kien (nm/bg/cl) trong moi nguoi cua PKSampler")
    ap.add_argument("--pk_view_mode", default="none", choices=["none", "diverse", "shared"],
                    help="lay mau da goc nhin trong PKSampler: none, diverse, hoac shared (cung tap goc cho ca batch)")
    ap.add_argument("--cross_view_triplet", action="store_true",
                    help="loc positive khac goc nhin trong Triplet Loss va nhan manh negative cung goc")
    ap.add_argument("--same_view_neg_weight", type=float, default=0.5,
                    help="trong so bo sung cho negative cung goc khi --cross_view_triplet (mac dinh 0.5)")
    ap.add_argument("--grl_weight", type=float, default=0.0,
                    help="he so toi da cua GRL View-Adversarial Classifier (0 = tat)")
    ap.add_argument("--val_metric", default="pool", choices=["pool", "pairwise"],
                    help="tieu chi chon checkpoint tot nhat tren val: pool (gating) hoac pairwise (11x10)")
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--decay_acc", type=float, default=0.0,
                    help="nguong train_acc (%%) bat dau giam lr theo cosine ve min_lr (vd 99.0; 0=tat)")
    ap.add_argument("--lr_schedule", default="acc", choices=["acc", "cosine"],
                    help="lich giam lr: acc (theo nguong decay_acc) hoac cosine (co dinh theo epoch sau warmup)")
    ap.add_argument("--min_lr", type=float, default=1e-5,
                    help="lr toi thieu khi giam lr (mac dinh 1e-5)")
    ap.add_argument("--ff_gei_m", type=int, default=0,
                    help="ban kinh cua so truot ff-GEI (2*m+1 frame quanh moi buoc, 0=tat)")
    ap.add_argument("--lstm_layers", type=int, default=1,
                    help="so tang LSTM chong len nhau (mac dinh 1)")
    ap.add_argument("--optimizer", default="adam",
                    choices=["adam", "sam", "asam", "sophia", "samsophia", "asamsophia"],
                    help="bo toi uu: adam (mac dinh), sam, asam, sophia, samsophia, hoac asamsophia")
    ap.add_argument("--rho", type=float, default=None,
                    help="ban kinh rho cho SAM/ASAM/Sophia (mac dinh: sam=0.05, asam=0.5, sophia=0.04, samsophia=0.02)")
    ap.add_argument("--sam_rho", type=float, default=None,
                    help="ban kinh nhieu SAM khi dung samsophia/asamsophia (mac dinh: samsophia=0.05, asamsophia=0.5)")
    ap.add_argument("--rho_schedule", default="none", choices=["none", "cos", "damped"],
                    help="lich thay doi ban kinh rho cua SAM/ASAM: none (co dinh), cos (+a -> -a), damped (a*cos(pi*t/T)*(1-t/T))")
    ap.add_argument("--metric_loss", default="triplet", choices=["triplet", "triplet_all", "supcon"],
                    help="ham metric loss khi triplet_weight > 0: triplet, triplet_all (OpenGait) hoac supcon")
    ap.add_argument("--arcface", action="store_true",
                    help="dung ArcFace / Sub-Center ArcFace thay cho Linear head thuong")
    ap.add_argument("--arcface_s", type=float, default=30.0,
                    help="he so scale s (ban kinh mat cau) cua ArcFace (mac dinh 30.0)")
    ap.add_argument("--arcface_m", type=float, default=0.35,
                    help="bien do goc margin m (radian) cua ArcFace (mac dinh 0.35)")
    ap.add_argument("--arcface_k", type=int, default=1,
                    help="so tam con moi lop cho Sub-Center ArcFace (mac dinh 1 = ArcFace chuan)")
    ap.add_argument("--switch_arcface_acc", type=float, default=0.0,
                    help="nguong train_acc (%%) bat dau chuyen sang ArcFace (0 = tat, dung arcface tu dau neu co --arcface)")
    ap.add_argument("--arcface_warmup", type=float, default=0.0,
                    help="so epoch tang dan bien do goc m tu 0 -> arcface_m (0 = bat ngay m)")
    ap.add_argument("--arcface_weight", type=float, default=0.15,
                    help="ty trong pha tron nhanh ArcFace trong Smooth Curriculum Blend (mac dinh 0.15)")
    ap.add_argument("--sophia_k", type=int, default=10,
                    help="chu ky cap nhat Hessian cua SophiaG (mac dinh 10 buoc)")
    ap.add_argument("--sophia_ef", type=float, default=0.0,
                    help="ty trong pha tron do cong Empirical Fisher toan phan (CE+Triplet) vao Sophia [0..1]")
    ap.add_argument("--ema_decay", type=float, default=0.0,
                    help="he so lam muot trong so Model EMA (vd 0.995; 0 = tat)")
    ap.add_argument("--min_save_epoch", type=int, default=0,
                    help="chi bat dau xet luu checkpoint tot nhat tu epoch nay tro di (tranh luu nham dinh nhieu som)")
    ap.add_argument("--val_every", type=int, default=1,
                    help="chu ky validate (epoch) khi epoch < min_save_epoch; tu min_save_epoch luon validate moi epoch")
    ap.add_argument("--amp", action="store_true",
                    help="bat mixed precision (torch.amp.autocast) khi train tren CUDA/ROCm")
    ap.add_argument("--amp_dtype", default="auto", choices=["auto", "fp16", "bf16"],
                    help="kieu du lieu AMP: auto (bf16 tren ROCm, fp16 tren CUDA), fp16, hoac bf16")
    ap.add_argument("--rocm_benchmark", action="store_true",
                    help="bat cudnn/MIOpen benchmark ngay ca tren ROCm (an toan cho model khong co 1x1 conv)")
    ap.add_argument("--aug", default="none", choices=AUG_CHOICES,
                    help="spatial gait augmentation tren GPU khi train: none, base, flip, coat, full")
    ap.add_argument("--aug_temporal", action="store_true",
                    help="(chi lstm/mean) bat temporal speed resampling [0.85x..1.15x] khi train")
    ap.add_argument("--train_sample", default="clip", choices=["clip", "full", "random"],
                    help="(chi chuoi T-frame) clip: 1 doan lien tiep; full: phan tang toan bo video; random: ngau nhien sap xep")
    # ---- cac huong nghien cuu moi (Giai doan 2, mac dinh tat 100%) ----
    ap.add_argument("--friendly_sam", action="store_true",
                    help="bat Friendly-SAM/ASAM (CVPR 2024): loc thanh phan gradient xung dot bang grad EMA")
    ap.add_argument("--friendly_lambda", type=float, default=0.9)
    ap.add_argument("--friendly_sigma", type=float, default=1.0)
    ap.add_argument("--swad", action="store_true",
                    help="bat SWAD (NeurIPS 2021): tich luy trung binh trong so day dac trong vung hoi tu val")
    ap.add_argument("--swad_start_epoch", type=int, default=0,
                    help="epoch bat dau SWAD (0 = tu min_save_epoch)")
    ap.add_argument("--swad_patience", type=int, default=6)
    ap.add_argument("--swad_step_freq", type=int, default=10)
    ap.add_argument("--xbm_size", type=int, default=0,
                    help="kich thuoc bo nho View-Aware XBM (CVPR 2020), vd 512/1024 (0 = tat)")
    ap.add_argument("--xbm_start_epoch", type=int, default=15)
    ap.add_argument("--rtm_weight", type=float, default=0.0,
                    help="trong so RTM tail-imposter loss (ECCV 2024, 0 = tat)")
    ap.add_argument("--rtm_beta", type=float, default=10.0)
    ap.add_argument("--opl_weight", type=float, default=0.0,
                    help="trong so Orthogonal Projection Loss (ICCV 2021, 0 = tat)")
    ap.add_argument("--opl_gamma", type=float, default=0.5)
    ap.add_argument("--koleo_weight", type=float, default=0.0,
                    help="trong so Class-aware KoLeo regularizer (DINOv2 TMLR 2024, 0 = tat)")
    ap.add_argument("--canon_weight", type=float, default=0.0,
                    help="trong so Canonical NM->CL/BG Prototype Alignment (0 = tat)")
    ap.add_argument("--canon_momentum", type=float, default=0.9)
    ap.add_argument("--logit_norm_tau", type=float, default=0.0,
                    help="nhiet do LogitNorm (ICML 2022) khi khong dung ArcFace (vd 0.07; 0 = tat)")
    ap.add_argument("--qace", action="store_true",
                    help="bat QAGait Quality-Adaptive Margin (AAAI 2024) cho ArcFace/SubArc")
    ap.add_argument("--qace_m", type=float, default=0.0,
                    help="margin co so rieng cho QACE (0 = dung --arcface_m)")
    ap.add_argument("--qace_h", type=float, default=0.333)
    # ---- model nang & tang toc / chung cat (mac dinh tat 100%) ----
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="bat gradient checkpointing cho deepgaitm / deepgaitmpart / deepgaitl2 / deepgaitl2part / deepgaitl3 de giam VRAM")
    ap.add_argument("--fast_p3d", choices=["auto", "on", "off"], default="auto",
                    help="dung duong chay 2D-P3D tuong duong toan hoc (auto: bat tren CUDA, tat tren ROCm)")
    ap.add_argument("--cautious", action="store_true",
                    help="dung CautiousAdamW (ICLR 2026) lam base optimizer cho adam/sam/asam")
    ap.add_argument("--sam_every", type=int, default=1,
                    help="Periodic-SAM/ASAM: chi chay 2 buoc SAM moi N batch (mac dinh 1; vd 2 nhanh hon ~30-35%%)")
    ap.add_argument("--teacher_ckpts", nargs="+", default=None,
                    help="danh sach checkpoint Teacher cho Relational KD (ho tro 1 hoac nhieu teacher)")
    ap.add_argument("--kd_weight", type=float, default=0.0,
                    help="trong so Relational Cosine Similarity KD (CVPR 2019, 0 = tat)")
    # ---- transfer learning / fine-tuning (mac dinh tat 100%) ----
    ap.add_argument("--pretrained", type=str, default=None,
                    help="duong dan checkpoint .pth de khoi tao trong so (tu bo qua lop head lech so lop)")
    ap.add_argument("--pretrained_skip_bn", action="store_true",
                    help="bo qua BNNeck (bn.* / part_neck.bn.*) khi load --pretrained")
    ap.add_argument("--backbone_lr_mult", type=float, default=1.0,
                    help="he so nhan LR cho backbone (vd 0.25 khi fine-tune; 1.0 = dong deu)")
    ap.add_argument("--freeze_backbone_epochs", type=int, default=0,
                    help="dong bang backbone trong N epoch dau de on dinh head moi (0 = tat)")
    ap.add_argument("--no_val", action="store_true",
                    help="tat validation (khi gop train+val), chi luu checkpoint EMA tai epoch cuoi")
    args = ap.parse_args()
    if args.sam_every < 1:
        sys.exit("--sam_every phai >= 1.")
    if args.backbone_lr_mult <= 0.0:
        sys.exit("--backbone_lr_mult phai > 0.")
    if args.freeze_backbone_epochs < 0:
        sys.exit("--freeze_backbone_epochs phai >= 0.")

    if args.tag and not re.fullmatch(r"[A-Za-z0-9]+", args.tag):
        sys.exit("--tag chi gom chu va so (khong dau gach).")
    if args.model != "lstm" and (args.incremental_loss or args.emb_pool != "mean"
                                 or args.lstm_layers != 1):
        sys.exit("--incremental_loss, --emb_pool last, --lstm_layers chi dung voi --model lstm.")
    if args.model in ("gei", "geihpp", "geipart") and args.aug_temporal:
        sys.exit("--aug_temporal chi dung voi model chuoi frame.")
    if args.arcface_k < 1:
        sys.exit("--arcface_k phai >= 1.")
    if args.val_every < 1:
        sys.exit("--val_every phai >= 1.")

    if args.batch_size is None:
        args.batch_size = 128 if args.model in ("gei", "geihpp", "geipart") else 16
    if args.rho is None and args.optimizer in ("sam", "asam", "sophia", "samsophia", "asamsophia"):
        args.rho = {
            "sam": 0.05, "asam": 0.5, "sophia": 0.04,
            "samsophia": 0.02, "asamsophia": 0.02,
        }[args.optimizer]

    ds_prefix = "oumvlp" if "oumvlp" in args.splits.lower() else "casiab"
    tag = f"{ds_prefix}_{args.model}" + (f"_{args.tag}" if args.tag else "") + f"_seed{args.seed}"
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"{tag}.pth")
    log_path = os.path.join(args.log_dir, f"{tag}.csv")
    if (os.path.exists(ckpt_path) or os.path.exists(log_path)) and not args.overwrite:
        sys.exit(f"{tag} da ton tai. Dung --overwrite neu muon ghi de.")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    is_rocm = bool(getattr(torch.version, "hip", None))
    if device.type == "cuda":
        # ROCm MIOpen GenericSearch co the loi kernel FP16 voi 1x1 Conv khi benchmark=True
        torch.backends.cudnn.benchmark = (not is_rocm) or args.rocm_benchmark
    amp_dtype = torch.bfloat16 if (args.amp_dtype == "bf16" or (args.amp_dtype == "auto" and is_rocm)) else torch.float16
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    print("Device:", device, "| run:", tag, "| amp:", use_amp, f"({amp_dtype})" if use_amp else "")
    print("Cau hinh:", {k: v for k, v in vars(args).items()
                        if k in ("lr", "dropout", "feat_dim", "batch_size", "T", "epochs",
                                 "clip_grad", "weight_decay", "warmup_epochs", "incremental_loss",
                                 "emb_pool", "eval_sample", "triplet_weight",
                                 "triplet_margin", "pk_k", "pk_balanced", "pk_view_mode",
                                 "cross_view_triplet", "same_view_neg_weight", "grl_weight", "val_metric",
                                 "label_smoothing",
                                 "decay_acc", "lr_schedule", "min_lr", "ff_gei_m", "lstm_layers",
                                 "optimizer", "rho", "sam_rho", "rho_schedule", "metric_loss",
                                 "arcface", "arcface_s", "arcface_m", "arcface_k",
                                 "switch_arcface_acc", "arcface_warmup", "arcface_weight",
                                 "sophia_k", "sophia_ef", "ema_decay", "min_save_epoch",
                                 "val_every", "amp", "amp_dtype", "fast_p3d", "aug", "aug_temporal", "train_sample",
                                 "friendly_sam", "friendly_lambda", "friendly_sigma",
                                 "swad", "swad_start_epoch", "swad_patience", "swad_step_freq",
                                 "xbm_size", "xbm_start_epoch", "rtm_weight", "rtm_beta",
                                 "opl_weight", "opl_gamma", "koleo_weight",
                                 "canon_weight", "canon_momentum",
                                 "logit_norm_tau", "qace", "qace_m", "qace_h")})

    sp = args.splits
    num_classes = json.load(open(os.path.join(sp, "split_info.json")))["num_train_classes"]
    print("num_classes:", num_classes)

    need_angle = bool(args.cross_view_triplet or args.grl_weight > 0.0 or args.xbm_size > 0 or args.rtm_weight > 0.0)
    need_cond = bool(args.canon_weight > 0.0)
    train_ds = make_dataset(args.model, f"{sp}/train.csv", args.frames, args.T, train=True,
                            eval_sample=args.eval_sample, ff_gei_m=args.ff_gei_m,
                            return_uint8=True, aug_temporal=args.aug_temporal,
                            return_angle=need_angle, return_cond=need_cond,
                            train_sample=args.train_sample)
    if args.no_val:
        val_g = val_p = None
    else:
        val_g = make_dataset(args.model, f"{sp}/val_gallery.csv", args.frames, args.T, train=False,
                             eval_sample=args.eval_sample, ff_gei_m=args.ff_gei_m, return_uint8=True)
        val_p = make_dataset(args.model, f"{sp}/val_probe.csv", args.frames, args.T, train=False,
                             eval_sample=args.eval_sample, ff_gei_m=args.ff_gei_m, return_uint8=True)

    gen = torch.Generator().manual_seed(args.seed)
    persist = args.num_workers > 0
    pin_mem = device.type == "cuda"
    if args.triplet_weight > 0:
        conds = train_ds.df["cond"].to_numpy() if (args.pk_balanced and "cond" in train_ds.df.columns) else None
        angles = train_ds.angles if args.pk_view_mode != "none" else None
        pk_sampler = PKSampler(train_ds.labels, batch_size=args.batch_size,
                               k=args.pk_k, seed=args.seed, conds=conds,
                               angles=angles, view_mode=args.pk_view_mode)
        train_loader = make_loader(
            train_ds, batch_size=args.batch_size, num_workers=args.num_workers,
            pin_memory=pin_mem, batch_sampler=pk_sampler,
            worker_init_fn=seed_worker, generator=gen, persistent=persist,
        )
    else:
        train_loader = make_loader(
            train_ds, batch_size=args.batch_size, num_workers=args.num_workers,
            pin_memory=pin_mem, shuffle=True, drop_last=True,
            worker_init_fn=seed_worker, generator=gen, persistent=persist,
        )
    val_bs = 64 if args.model in ("gei", "geihpp", "geipart") else 16
    if args.no_val:
        val_g_loader = val_p_loader = None
    else:
        val_g_loader = make_loader(val_g, batch_size=val_bs, num_workers=args.num_workers,
                                   pin_memory=pin_mem, shuffle=False, persistent=persist)
        val_p_loader = make_loader(val_p, batch_size=val_bs, num_workers=args.num_workers,
                                   pin_memory=pin_mem, shuffle=False, persistent=persist)

    head_classes = num_classes * args.arcface_k if args.arcface else num_classes
    model = build_model(args.model, head_classes, args.dropout, args.emb_pool,
                        feat_dim=args.feat_dim, lstm_layers=args.lstm_layers).to(device)
    if args.pretrained:
        load_pretrained_weights(model, args.pretrained, skip_bn=args.pretrained_skip_bn)
    if args.grad_ckpt and hasattr(model, "set_grad_ckpt"):
        model.set_grad_ckpt(True)
        print("Gradient checkpointing: ON")
    use_fast_p3d = (args.fast_p3d == "on") or (args.fast_p3d == "auto" and device.type == "cuda" and not is_rocm)
    n_p3d = 0
    for _m in model.modules():
        if hasattr(_m, "fast_p3d"):
            _m.fast_p3d = use_fast_p3d
            n_p3d += 1
    if n_p3d > 0:
        print(f"2D-P3D fast path: {'ON' if use_fast_p3d else 'OFF'} ({n_p3d} blocks, mode={args.fast_p3d})")
    teachers = []
    if args.teacher_ckpts and args.kd_weight > 0.0:
        teachers = load_frozen_teachers(args.teacher_ckpts, device)
        for _tm, _ in teachers:
            for _m in _tm.modules():
                if hasattr(_m, "fast_p3d"):
                    _m.fast_p3d = use_fast_p3d
        print(f"Relational KD: loaded {len(teachers)} frozen teacher(s), kd_weight={args.kd_weight}")
    if args.arcface and args.switch_arcface_acc == 0.0 and args.arcface_warmup == 0.0:
        if hasattr(model, "forward_parts"):
            model.part_neck.part_bias.requires_grad_(False)
        elif getattr(model, "head", None) is not None and model.head.bias is not None:
            model.head.bias.requires_grad_(False)
    print("Tham so:", sum(p.numel() for p in model.parameters()))
    view_head = None
    ang_lut = None
    min_ang = max_ang = 0
    if args.grl_weight > 0.0:
        uniq_angs = sorted({int(a) for a in train_ds.angles})
        min_ang, max_ang = min(uniq_angs), max(uniq_angs)
        ang_lut = torch.full((max_ang - min_ang + 1,), -1, dtype=torch.long, device=device)
        for vid, av in enumerate(uniq_angs):
            ang_lut[av - min_ang] = vid
        emb_dim = (model.head.in_features if getattr(model, "head", None) is not None
                   else (args.feat_dim or DEFAULT_FEAT_DIM[args.model]))
        view_head = nn.Sequential(
            nn.Linear(emb_dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, len(uniq_angs)),
        ).to(device)
        print(f"GRL View-Adversarial: {len(uniq_angs)} views, grl_weight={args.grl_weight}")

    train_params = list(model.parameters()) + (list(view_head.parameters()) if view_head is not None else [])
    opt_params = train_params
    if args.backbone_lr_mult != 1.0:
        bb_mod = get_backbone_module(model)
        bb_ids = {id(p) for p in bb_mod.parameters()} if bb_mod is not None else set()
        bb_params = [p for p in model.parameters() if id(p) in bb_ids]
        head_params = [p for p in train_params if id(p) not in bb_ids]
        if bb_params and head_params:
            opt_params = [
                {"params": bb_params, "lr": args.lr * args.backbone_lr_mult, "lr_mult": args.backbone_lr_mult},
                {"params": head_params, "lr": args.lr, "lr_mult": 1.0},
            ]
            print(f"Differential LR: backbone={len(bb_params)} tensors (x{args.backbone_lr_mult:.3g}), "
                  f"head/other={len(head_params)} tensors (x1.0)")
        else:
            print("Differential LR: khong tach duoc backbone/head, giu nguyen LR dong deu.")
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.cautious:
        base_opt_cls = CautiousAdamW
        opt_kwargs = {"lr": args.lr, "weight_decay": args.weight_decay}
    else:
        base_opt_cls = optim.AdamW if args.weight_decay > 0 else optim.Adam
        opt_kwargs = {"lr": args.lr, "weight_decay": args.weight_decay} if args.weight_decay > 0 else {"lr": args.lr}
    if args.optimizer == "sam":
        optimizer = SAM(opt_params, base_opt_cls, rho=args.rho, adaptive=False,
                        friendly=args.friendly_sam, friendly_lambda=args.friendly_lambda,
                        friendly_sigma=args.friendly_sigma, **opt_kwargs)
    elif args.optimizer == "asam":
        optimizer = SAM(opt_params, base_opt_cls, rho=args.rho, adaptive=True,
                        friendly=args.friendly_sam, friendly_lambda=args.friendly_lambda,
                        friendly_sigma=args.friendly_sigma, **opt_kwargs)
    elif args.optimizer == "sophia":
        optimizer = SophiaG(opt_params, lr=args.lr, rho=args.rho,
                            weight_decay=args.weight_decay, ef_weight=args.sophia_ef)
    elif args.optimizer in ("samsophia", "asamsophia"):
        is_adaptive = (args.optimizer == "asamsophia")
        sam_rho = args.sam_rho if args.sam_rho is not None else (0.5 if is_adaptive else 0.05)
        ef_w = args.sophia_ef if args.sophia_ef > 0.0 else 1.0
        optimizer = SAM(
            opt_params, SophiaG, rho=sam_rho, adaptive=is_adaptive,
            friendly=args.friendly_sam, friendly_lambda=args.friendly_lambda,
            friendly_sigma=args.friendly_sigma,
            base_rho=args.rho, lr=args.lr, betas=(0.9, 0.999),
            weight_decay=args.weight_decay, ef_weight=ef_w,
        )
    else:
        optimizer = base_opt_cls(opt_params, **opt_kwargs)

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    emb_dim_global = (model.head.in_features if getattr(model, "head", None) is not None
                      else (args.feat_dim or DEFAULT_FEAT_DIM[args.model]))
    xbm = ViewAwareXBM(args.xbm_size, emb_dim_global, device) if args.xbm_size > 0 else None
    canon_aligner = (CanonicalNMAligner(num_classes, emb_dim_global, args.canon_momentum, device)
                     if args.canon_weight > 0.0 else None)
    qace_tracker = QualityMarginTracker() if args.qace else None
    swad_start = args.swad_start_epoch if args.swad_start_epoch > 0 else max(1, args.min_save_epoch)
    swad = (SWADAccumulator(start_epoch=swad_start, patience=args.swad_patience, step_freq=args.swad_step_freq)
            if args.swad else None)

    scheduler = None
    warm_iters = int(args.warmup_epochs * len(train_loader))
    if warm_iters > 0:
        sched_opt = (optimizer.base_optimizer
                     if args.optimizer in ("sam", "asam", "samsophia", "asamsophia")
                     else optimizer)
        scheduler = optim.lr_scheduler.LambdaLR(
            sched_opt, lambda it: min(1.0, (it + 1) / warm_iters))

    with open(log_path, "w", newline="") as f:
        hdr = ["epoch", "train_loss", "train_acc", "val_nm", "val_bg", "val_cl", "val_mean"]
        if args.val_metric == "pairwise":
            hdr += ["val_pw_nm", "val_pw_bg", "val_pw_cl", "val_pw_mean"]
        csv.writer(f).writerow(hdr)

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    best = -1.0
    best_epoch = 0
    decay_start_epoch = None
    warm_end_epoch = int(math.ceil(args.warmup_epochs))
    global_step = 0
    active_arcface = args.arcface and (args.switch_arcface_acc == 0.0)
    arcface_start_epoch = 1 if active_arcface else None
    base_sam_rho = (optimizer.param_groups[0].get("sam_rho", args.rho)
                    if args.optimizer in ("sam", "asam", "samsophia", "asamsophia") else None)
    for epoch in range(1, args.epochs + 1):
        if args.freeze_backbone_epochs > 0 and epoch == 1:
            n_frz = set_backbone_requires_grad(model, False)
            print(f"  -> Epoch 1: DONG BANG backbone ({n_frz} tensors) trong {args.freeze_backbone_epochs} epoch dau")
        elif args.freeze_backbone_epochs > 0 and epoch == args.freeze_backbone_epochs + 1:
            n_unf = set_backbone_requires_grad(model, True)
            print(f"  -> Epoch {epoch}: MO BANG backbone ({n_unf} tensors)")

        if args.lr_schedule == "cosine" and epoch > warm_end_epoch:
            scheduler = None
            rem = max(1, args.epochs - warm_end_epoch)
            prog = min(1.0, (epoch - warm_end_epoch) / rem)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)
        elif decay_start_epoch is not None:
            scheduler = None
            rem = max(1, args.epochs - decay_start_epoch)
            prog = min(1.0, (epoch - decay_start_epoch) / rem)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)

        cur_sam_rho = base_sam_rho
        if base_sam_rho is not None and args.rho_schedule != "none":
            if args.rho_schedule == "cos":
                u = (epoch - 1) / max(1, args.epochs - 1)
                cur_sam_rho = base_sam_rho * math.cos(math.pi * u)
            elif args.rho_schedule == "damped":
                u = (epoch - 1) / max(1, args.epochs)
                cur_sam_rho = base_sam_rho * math.cos(math.pi * u) * (1.0 - u)
            for pg in optimizer.param_groups:
                pg["sam_rho"] = cur_sam_rho

        if active_arcface:
            if args.arcface_warmup > 0 and arcface_start_epoch is not None:
                m_prog = min(1.0, (epoch - arcface_start_epoch + 1) / args.arcface_warmup)
                cur_m = args.arcface_m * m_prog
            else:
                cur_m = args.arcface_m
        else:
            cur_m = 0.0

        model.train()
        if view_head is not None:
            view_head.train()
        p_grl = epoch / max(1, args.epochs)
        cur_grl = args.grl_weight * (2.0 / (1.0 + math.exp(-5.0 * p_grl)) - 1.0) if args.grl_weight > 0.0 else 0.0
        run_loss, correct, total = 0.0, 0, 0
        for batch_idx, batch in enumerate(train_loader):
            x, y = batch[0], batch[1]
            idx_b = 2
            ang = None
            is_nm = None
            if need_angle:
                ang = batch[idx_b].to(device, non_blocking=True)
                idx_b += 1
            if need_cond:
                is_nm = batch[idx_b].to(device, non_blocking=True)
            cur_bank = xbm.get() if (xbm is not None and epoch >= args.xbm_start_epoch) else None
            x = to_float_input(x, device)
            if args.aug != "none":
                if ang is not None:
                    x, ang = augment_gait_batch(x, args.aug, ang=ang)
                else:
                    x = augment_gait_batch(x, args.aug)
            view_targets = (ang_lut[(ang - min_ang).clamp(0, max_ang - min_ang)]
                            if (view_head is not None and ang is not None) else None)
            y = y.to(device, non_blocking=True)
            teacher_emb = None
            if teachers:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    t_list = []
                    for tm, t_flip in teachers:
                        te = F.normalize(tm.embed(x).float(), p=2, dim=1)
                        if t_flip:
                            te_f = F.normalize(tm.embed(torch.flip(x, dims=[-1])).float(), p=2, dim=1)
                            te = F.normalize(te + te_f, p=2, dim=1)
                        t_list.append(te)
                    teacher_emb = t_list[0] if len(t_list) == 1 else F.normalize(torch.cat(t_list, dim=1), p=2, dim=1)
            use_sam_step = (args.optimizer in ("sam", "asam", "samsophia", "asamsophia")
                            and (batch_idx % args.sam_every == 0))
            if use_sam_step:
                optimizer.zero_grad(set_to_none=True)
                # Giu nguyen mask Dropout giua buoc 1 va buoc 2 cua SAM/ASAM
                # de gradient diff (g_adv - g_base) cua samsophia khong dinh nhieu Dropout.
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                enable_running_stats(model)
                if view_head is not None:
                    enable_running_stats(view_head)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, out, emb = compute_batch_loss(
                        model, x, y, criterion, args,
                        active_arcface=active_arcface, cur_m=cur_m, ang=ang,
                        view_head=view_head, view_targets=view_targets, grl_lambda=cur_grl,
                        bank=cur_bank, is_nm=is_nm, canon_aligner=canon_aligner,
                        qace_tracker=qace_tracker, update_qace=True, teacher_emb=teacher_emb,
                    )
                scaler.scale(loss).backward()
                if use_scaler:
                    scaler.unscale_(optimizer)
                if use_amp and not torch.isfinite(optimizer._grad_norm()):
                    optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.update()
                    continue
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(train_params, args.clip_grad)
                optimizer.first_step(zero_grad=True)
                if use_scaler:
                    scaler.update()

                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)
                disable_running_stats(model)
                if view_head is not None:
                    disable_running_stats(view_head)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss2, _, _ = compute_batch_loss(
                        model, x, y, criterion, args,
                        active_arcface=active_arcface, cur_m=cur_m, ang=ang,
                        view_head=view_head, view_targets=view_targets, grl_lambda=cur_grl,
                        bank=cur_bank, is_nm=is_nm, canon_aligner=canon_aligner,
                        qace_tracker=qace_tracker, update_qace=False, teacher_emb=teacher_emb,
                    )
                scaler.scale(loss2).backward()
                if use_scaler:
                    scaler.unscale_(optimizer)
                if use_amp and not torch.isfinite(optimizer._grad_norm()):
                    for pg in optimizer.param_groups:
                        for p in pg["params"]:
                            if "old_p" in optimizer.state[p]:
                                p.data.copy_(optimizer.state[p]["old_p"])
                    optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.update()
                    continue
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(train_params, args.clip_grad)
                if args.optimizer in ("samsophia", "asamsophia"):
                    optimizer.second_step(zero_grad=True, bs=x.size(0))
                else:
                    optimizer.second_step(zero_grad=True)
                if use_scaler:
                    scaler.update()
            elif args.optimizer in ("sam", "asam", "samsophia", "asamsophia"):
                # Periodic-SAM/ASAM: buoc trung gian dung base_optimizer (1 luot forward/backward)
                enable_running_stats(model)
                if view_head is not None:
                    enable_running_stats(view_head)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, out, emb = compute_batch_loss(
                        model, x, y, criterion, args,
                        active_arcface=active_arcface, cur_m=cur_m, ang=ang,
                        view_head=view_head, view_targets=view_targets, grl_lambda=cur_grl,
                        bank=cur_bank, is_nm=is_nm, canon_aligner=canon_aligner,
                        qace_tracker=qace_tracker, update_qace=True, teacher_emb=teacher_emb,
                    )
                scaler.scale(loss).backward()
                if use_scaler:
                    scaler.unscale_(optimizer.base_optimizer)
                if use_amp and not torch.isfinite(optimizer._grad_norm()):
                    optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.update()
                    continue
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(train_params, args.clip_grad)
                if args.optimizer in ("samsophia", "asamsophia"):
                    scaler.step(optimizer.base_optimizer, bs=x.size(0))
                else:
                    scaler.step(optimizer.base_optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            elif args.optimizer == "sophia":
                enable_running_stats(model)
                if view_head is not None:
                    enable_running_stats(view_head)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, out, emb = compute_batch_loss(
                        model, x, y, criterion, args,
                        active_arcface=active_arcface, cur_m=cur_m, ang=ang,
                        view_head=view_head, view_targets=view_targets, grl_lambda=cur_grl,
                        bank=cur_bank, is_nm=is_nm, canon_aligner=canon_aligner,
                        qace_tracker=qace_tracker, update_qace=True, teacher_emb=teacher_emb,
                    )
                scaler.scale(loss).backward()
                if use_scaler:
                    scaler.unscale_(optimizer)
                if use_amp and not all(torch.isfinite(p.grad).all() for p in train_params if p.grad is not None):
                    optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.update()
                    continue
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(train_params, args.clip_grad)
                scaler.step(optimizer, bs=x.size(0))
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                if global_step % args.sophia_k == 0:
                    disable_running_stats(model)
                    use_arc_h = active_arcface and (
                        (args.switch_arcface_acc == 0.0 and args.arcface_warmup == 0.0)
                        or args.arcface_weight >= 0.5
                    )
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        if hasattr(model, "forward_parts"):
                            p_logits, _, p_post = model.forward_parts(x)
                            P_cnt = p_logits.size(1)
                            if use_arc_h:
                                out_h = torch.stack([
                                    arcface_logits(
                                        p_post[:, p], model.part_neck.part_head_weight(p), y,
                                        s=args.arcface_s, m=0.0, k=args.arcface_k
                                    )
                                    for p in range(P_cnt)
                                ], dim=1).mean(dim=1)
                            else:
                                out_h = p_logits
                                if args.arcface and args.arcface_k > 1:
                                    out_h = out_h.view(out_h.size(0), P_cnt, -1, args.arcface_k).max(dim=-1).values
                                out_h = out_h.mean(dim=1)
                        elif use_arc_h:
                            emb_h = model.embed(x)
                            out_h = arcface_logits(emb_h, model.head.weight, y,
                                                   s=args.arcface_s, m=0.0, k=args.arcface_k)
                        else:
                            out_h = model(x)
                            if args.arcface and args.arcface_k > 1:
                                out_h = out_h.view(out_h.size(0), -1, args.arcface_k).max(dim=2).values
                        out_h_f = out_h.float()
                        with torch.no_grad():
                            y_hat = torch.distributions.Categorical(logits=out_h_f.detach()).sample()
                        loss_h = F.cross_entropy(out_h_f, y_hat)
                    loss_h.backward()
                    optimizer.update_hessian()
                    optimizer.zero_grad(set_to_none=True)
                    enable_running_stats(model)
                global_step += 1
            else:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, out, emb = compute_batch_loss(
                        model, x, y, criterion, args,
                        active_arcface=active_arcface, cur_m=cur_m, ang=ang,
                        view_head=view_head, view_targets=view_targets, grl_lambda=cur_grl,
                        bank=cur_bank, is_nm=is_nm, canon_aligner=canon_aligner,
                        qace_tracker=qace_tracker, update_qace=True, teacher_emb=teacher_emb,
                    )
                scaler.scale(loss).backward()
                if use_scaler:
                    scaler.unscale_(optimizer)
                if use_amp and not all(torch.isfinite(p.grad).all() for p in train_params if p.grad is not None):
                    optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.update()
                    continue
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(train_params, args.clip_grad)
                scaler.step(optimizer)
                scaler.update()

            if xbm is not None and epoch >= args.xbm_start_epoch:
                xbm.enqueue(emb, y, ang)
            if canon_aligner is not None and is_nm is not None:
                canon_aligner.update(emb, y, is_nm)
            if ema is not None:
                ema.update(model)
            if swad is not None:
                swad.on_step(model, epoch)
            if scheduler is not None:
                scheduler.step()
            run_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        tr_loss = run_loss / max(1, len(train_loader))
        tr_acc = 100 * correct / max(1, total)

        if args.arcface and args.switch_arcface_acc > 0 and not active_arcface and tr_acc >= args.switch_arcface_acc:
            active_arcface = True
            arcface_start_epoch = epoch + 1
            print(f"  -> train_acc {tr_acc:.2f}% >= {args.switch_arcface_acc:.1f}%, "
                  f"BAT ArcFace (m={args.arcface_m}, s={args.arcface_s}, warmup={args.arcface_warmup}) tu epoch {epoch + 1}")

        cur_lr = optimizer.param_groups[-1]["lr"]
        bb_lr_str = f" (bb={optimizer.param_groups[0]['lr']:.2e})" if len(optimizer.param_groups) > 1 else ""
        m_str = f" m={cur_m:.3f}" if args.arcface else ""
        rho_str = f" rho={cur_sam_rho:+.4f}" if (cur_sam_rho is not None and args.rho_schedule != "none") else ""
        do_val = (not args.no_val) and ((epoch >= args.min_save_epoch) or (epoch % args.val_every == 0) or (epoch == args.epochs))

        pw_nm = pw_bg = pw_cl = pw_mean = float("nan")
        if do_val:
            # --- validation open-set: embedding + cosine tren nguoi chua tung thay ---
            if ema is not None:
                ema.apply_shadow(model)
            g_emb = extract_embeddings(model, val_g, device, val_bs, args.num_workers,
                                       loader=val_g_loader, amp=use_amp)
            p_emb = extract_embeddings(model, val_p, device, val_bs, args.num_workers,
                                       loader=val_p_loader, amp=use_amp)
            res, _ = rank1_openset(val_g.df, g_emb, val_p.df, p_emb)

            r_nm = res.get("nm", float("nan"))
            r_bg = res.get("bg", float("nan"))
            r_cl = res.get("cl", float("nan"))
            r_mean = res["mean"]
            cond_str = (f"NM {r_nm:.1f} BG {r_bg:.1f} CL {r_cl:.1f}"
                        if "bg" in res or "cl" in res else f"NM {r_nm:.2f}")

            if args.val_metric == "pairwise":
                pw_res, _ = rank1_pairwise_openset(val_g.df, g_emb, val_p.df, p_emb)
                pw_nm = pw_res.get("nm", float("nan"))
                pw_bg = pw_res.get("bg", float("nan"))
                pw_cl = pw_res.get("cl", float("nan"))
                pw_mean = pw_res["mean"]
                sel_score = pw_mean
                pw_cond_str = (f"NM {pw_nm:.1f} BG {pw_bg:.1f} CL {pw_cl:.1f}"
                               if "bg" in pw_res or "cl" in pw_res else f"NM {pw_nm:.2f}")
                val_log_str = (f"val Pool {cond_str} mean {r_mean:.2f} | "
                               f"val 11x10 {pw_cond_str} mean {pw_mean:.2f}")
            else:
                sel_score = r_mean
                val_log_str = f"val Rank-1 {cond_str} mean {r_mean:.2f}"

            print(f"Epoch [{epoch}/{args.epochs}] lr {cur_lr:.2e}{bb_lr_str}{rho_str}{m_str} loss {tr_loss:.4f} acc {tr_acc:.2f}% | "
                  f"{val_log_str}")

            can_save = (epoch >= args.min_save_epoch) or (epoch == args.epochs and best_epoch == 0)
            if can_save and sel_score > best:
                best, best_epoch = sel_score, epoch
                ckpt_obj = {
                    "model": model.state_dict(), "args": vars(args),
                    "num_classes": num_classes, "epoch": epoch,
                    "val_mean": best, "val_pool_mean": r_mean, "val_metric": args.val_metric,
                }
                if args.val_metric == "pairwise":
                    ckpt_obj["val_pw_mean"] = pw_mean
                torch.save(ckpt_obj, ckpt_path)
                print(f"  -> saved (best val {args.val_metric} Rank-1 {best:.2f})")

            if ema is not None:
                ema.restore(model)
            if swad is not None:
                swad.on_val(model, epoch, sel_score)
        else:
            r_nm = r_bg = r_cl = r_mean = float("nan")
            val_msg = "val (no_val)" if args.no_val else f"val (bo qua, val_every={args.val_every})"
            print(f"Epoch [{epoch}/{args.epochs}] lr {cur_lr:.2e}{bb_lr_str}{rho_str}{m_str} loss {tr_loss:.4f} acc {tr_acc:.2f}% | "
                  f"{val_msg}")

        if args.lr_schedule == "acc" and args.decay_acc > 0 and decay_start_epoch is None and tr_acc >= args.decay_acc:
            decay_start_epoch = epoch
            print(f"  -> train_acc {tr_acc:.2f}% >= {args.decay_acc:.1f}%, "
                  f"bat dau giam lr theo cosine tu epoch {epoch + 1} ve {args.min_lr:.1e}")

        with open(log_path, "a", newline="") as f:
            row = [epoch, tr_loss, tr_acc, r_nm, r_bg, r_cl, r_mean]
            if args.val_metric == "pairwise":
                row += [pw_nm, pw_bg, pw_cl, pw_mean]
            csv.writer(f).writerow(row)

    if args.no_val:
        if swad is not None:
            print("  [SWAD] bo qua vi --no_val dang bat.")
        if ema is not None:
            ema.apply_shadow(model)
        ckpt_obj = {
            "model": model.state_dict(), "args": vars(args),
            "num_classes": num_classes, "epoch": args.epochs,
            "val_mean": 0.0, "val_pool_mean": 0.0,
            "val_metric": "none", "no_val": True,
        }
        torch.save(ckpt_obj, ckpt_path)
        if ema is not None:
            ema.restore(model)
        best, best_epoch = 0.0, args.epochs
        print(f"Xong (--no_val). Saved final epoch {args.epochs} (EMA={ema is not None}) -> {ckpt_path}")
        return

    if swad is not None and swad.has_average():
        swad_state = swad.get_averaged_state(model.state_dict())
        model.load_state_dict(swad_state, strict=True)
        recompute_bn_stats(model, train_loader, device, max_batches=200)
        g_emb = extract_embeddings(model, val_g, device, val_bs, args.num_workers,
                                   loader=val_g_loader, amp=use_amp)
        p_emb = extract_embeddings(model, val_p, device, val_bs, args.num_workers,
                                   loader=val_p_loader, amp=use_amp)
        sw_pool, _ = rank1_openset(val_g.df, g_emb, val_p.df, p_emb)
        sw_pw_mean = float("nan")
        if args.val_metric == "pairwise":
            sw_pw, _ = rank1_pairwise_openset(val_g.df, g_emb, val_p.df, p_emb)
            sw_pw_mean = sw_pw["mean"]
            sw_score = sw_pw_mean
        else:
            sw_score = sw_pool["mean"]
        print(f"  [SWAD] n_avg={swad.best_n if swad.best_n > 0 else swad.cur_n} "
              f"(val_ep={swad.best_val_epoch}) | swad val Pool {sw_pool['mean']:.2f}"
              + (f" | 11x10 {sw_pw_mean:.2f}" if args.val_metric == "pairwise" else "")
              + f" vs best_single {best:.2f} (ep {best_epoch})")
        if sw_score >= best:
            best, best_epoch = sw_score, swad.best_val_epoch
            ckpt_obj = {
                "model": model.state_dict(), "args": vars(args),
                "num_classes": num_classes, "epoch": best_epoch,
                "val_mean": best, "val_pool_mean": sw_pool["mean"],
                "val_metric": args.val_metric, "swad_selected": True,
            }
            if args.val_metric == "pairwise":
                ckpt_obj["val_pw_mean"] = sw_pw_mean
            torch.save(ckpt_obj, ckpt_path)
            print(f"  -> saved SWAD checkpoint (val {args.val_metric} Rank-1 {best:.2f})")

    print(f"Xong. Best epoch {best_epoch}, val {args.val_metric} Rank-1 {best:.2f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
