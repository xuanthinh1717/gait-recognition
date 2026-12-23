"""
evaluate_ensemble_v2.py

Danh gia ket hop (Ensemble) embedding da chuan hoa L2 cua nhieu checkpoint
(vi du: mean + lstm, hoac meanhpp + bilstmhpp) ma khong can train lai.

Vi du:
    python -m src.evaluation.evaluate_ensemble_v2 ^
        --ckpts path/to/mean_seed1.pth path/to/lstm_seed1.pth ^
        --weights 0.5 0.5 --eval_clips 5 --amp
"""
import argparse
import json
import os

import numpy as np
import torch

from src.evaluation.openset_utils_v2 import (
    CONDS, _l2norm, apply_postproc, build_model, extract_embeddings,
    fit_train_hubness, fit_train_postproc, make_dataset, rank1_openset,
    rank1_pairwise_openset, should_tta_flip,
)


def extract_for_ckpt(ckpt_path, split, splits_dir, frames, device, num_workers,
                     eval_clips=5, eval_trim=0.0, amp=False, tta_flip=False, pp_state=None):
    ck = torch.load(ckpt_path, map_location=device)
    a = ck["args"]
    head_classes = ck["num_classes"] * a.get("arcface_k", 1) if a.get("arcface") else ck["num_classes"]
    model = build_model(
        a["model"], head_classes, a["dropout"],
        pool=a.get("emb_pool", "mean"),
        feat_dim=a.get("feat_dim", None),
        lstm_layers=a.get("lstm_layers", 1),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    eval_sample = a.get("eval_sample", "center")
    ff_gei_m = a.get("ff_gei_m", 0)
    g = make_dataset(
        a["model"], f"{splits_dir}/{split}_gallery.csv", frames, a["T"],
        train=False, eval_sample=eval_sample, ff_gei_m=ff_gei_m,
        eval_clips=eval_clips, return_uint8=True, eval_trim=eval_trim,
    )
    p = make_dataset(
        a["model"], f"{splits_dir}/{split}_probe.csv", frames, a["T"],
        train=False, eval_sample=eval_sample, ff_gei_m=ff_gei_m,
        eval_clips=eval_clips, return_uint8=True, eval_trim=eval_trim,
    )
    bs = 64 if a["model"] in ("gei", "geihpp", "geipart") else (max(4, 16 // eval_clips) if eval_clips > 1 else 16)
    g_emb = _l2norm(extract_embeddings(model, g, device, bs, num_workers, amp=amp, tta_flip=tta_flip))
    p_emb = _l2norm(extract_embeddings(model, p, device, bs, num_workers, amp=amp, tta_flip=tta_flip))
    if pp_state is not None:
        g_emb = apply_postproc(g_emb, pp_state)
        p_emb = apply_postproc(p_emb, pp_state)
    return g.df, g_emb, p.df, p_emb


def fit_pp_for_ckpt(ckpt_path, splits_dir, frames, device, num_workers,
                    eval_trim=0.0, amp=False, tta_flip=False,
                    postproc="none", whiten_reg=1e-2, whiten_alpha=0.5,
                    return_train_emb=False):
    if postproc == "none" and not return_train_emb:
        return None
    ck = torch.load(ckpt_path, map_location=device)
    a = ck["args"]
    head_classes = ck["num_classes"] * a.get("arcface_k", 1) if a.get("arcface") else ck["num_classes"]
    model = build_model(
        a["model"], head_classes, a["dropout"],
        pool=a.get("emb_pool", "mean"),
        feat_dim=a.get("feat_dim", None),
        lstm_layers=a.get("lstm_layers", 1),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tr = make_dataset(
        a["model"], f"{splits_dir}/train.csv", frames, a["T"],
        train=False, eval_sample=a.get("eval_sample", "center"),
        ff_gei_m=a.get("ff_gei_m", 0), eval_clips=1, return_uint8=True, eval_trim=eval_trim,
    )
    bs = 64 if a["model"] in ("gei", "geihpp", "geipart") else 16
    tr_emb = extract_embeddings(model, tr, device, bs, num_workers, amp=amp, tta_flip=tta_flip)
    pp_state = fit_train_postproc(tr_emb, mode=postproc, reg=whiten_reg, alpha=whiten_alpha) if postproc != "none" else None
    if return_train_emb:
        tr_out = apply_postproc(tr_emb, pp_state) if pp_state is not None else _l2norm(tr_emb)
        return pp_state, tr_out
    return pp_state


def search_auto_weights(vg_df, vg_embs, vp_df, vp_embs, mode="concat", n_samples=200, seed=42):
    """Tim trong so toi uu tren tap val theo Pairwise 11x10 mean (khong cham Test)."""
    M = len(vg_embs)
    if M <= 1:
        return [1.0] * M, 0.0, [0.0] * M
    rng = np.random.default_rng(seed)
    scores = []
    for i in range(M):
        pw, _ = rank1_pairwise_openset(vg_df, vg_embs[i], vp_df, vp_embs[i])
        scores.append(pw["mean"])
    scores = np.array(scores, dtype=np.float64)
    candidates = [np.ones(M) / M]
    # Weight proportional to val excess over baseline
    base = scores.min() - 1.0
    w_prop = np.clip(scores - base, 0.05, None)
    candidates.append(w_prop / w_prop.sum())
    w_pow = np.exp((scores - scores.max()) * 0.5)
    candidates.append(w_pow / w_pow.sum())
    # Dirichlet samples centered around uniform and proportional
    for alpha in (2.0, 5.0, 12.0):
        for _ in range(n_samples // 3):
            candidates.append(rng.dirichlet(np.full(M, alpha)))
    best_w, best_s = candidates[0], -1.0
    for w in candidates:
        gc = combine_embeddings(vg_embs, w, mode=mode)
        pc = combine_embeddings(vp_embs, w, mode=mode)
        pw, _ = rank1_pairwise_openset(vg_df, gc, vp_df, pc)
        if pw["mean"] > best_s:
            best_s = pw["mean"]
            best_w = w
    return [float(x) for x in best_w], float(best_s), [float(x) for x in scores]


def combine_embeddings(emb_list, weights, mode="concat"):
    """
    Ket hop nhieu L2-normalized embedding:
        - concat: noi vector [sqrt(w_i) * e_i] (ho tro khac so chieu, vd 256 + 1024)
        - sum   : cong co trong so sum(w_i * e_i) (yeu cau cung so chieu)
    """
    if mode == "sum":
        out = sum(w * e for w, e in zip(weights, emb_list))
    else:
        out = np.concatenate([np.sqrt(w) * e for w, e in zip(weights, emb_list)], axis=1)
    return _l2norm(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="danh sach checkpoint cho 1 lan ensemble")
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="trong so tung model (mac dinh bang nhau)")
    ap.add_argument("--combine", default="concat", choices=["concat", "sum"],
                    help="concat ho tro model khac chieu; sum yeu cau cung chieu")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--splits", default="data/splits_v2")
    ap.add_argument("--frames", default="data/npy/casiab_v2/frames.npy")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--eval_clips", type=int, default=5)
    ap.add_argument("--eval_trim", type=float, default=0.0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--tta_flip", action="store_true", help="bat Horizontal Flip TTA khi trich embedding")
    ap.add_argument("--tta_flip_auto", action="store_true",
                    help="tu dong bat TTA Flip CHI cho cac model duoc train co Flip")
    ap.add_argument("--postproc", default="none", choices=["none", "center", "whiten"],
                    help="hau xu ly tung model fit thuan tren Train: none, center, whiten")
    ap.add_argument("--whiten_reg", type=float, default=1e-2)
    ap.add_argument("--whiten_alpha", type=float, default=0.5)
    ap.add_argument("--hub_norm", default="none", choices=["none", "csls", "dis"],
                    help="khu hubness bang Query Bank tu tap Train (QB-Norm / CSLS-Train): none, csls, dis")
    ap.add_argument("--hub_k", type=int, default=10)
    ap.add_argument("--hub_alpha", type=float, default=0.5)
    ap.add_argument("--auto_weights", action="store_true",
                    help="tu toi uu trong so tren tap val theo Pairwise 11x10 mean")
    ap.add_argument("--out", default="", help="duong dan luu ket qua JSON (tuy chon)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tta_flags = []
    for path in args.ckpts:
        if args.tta_flip_auto:
            ck_meta = torch.load(path, map_location="cpu")
            tta_flags.append(should_tta_flip(ck_meta.get("args", {})))
            del ck_meta
        else:
            tta_flags.append(bool(args.tta_flip))
    pp_states, tr_embs = [], []
    need_tr = args.hub_norm != "none"
    for path, tf in zip(args.ckpts, tta_flags):
        res = fit_pp_for_ckpt(
            path, args.splits, args.frames, device, args.num_workers,
            args.eval_trim, args.amp, tf,
            args.postproc, args.whiten_reg, args.whiten_alpha,
            return_train_emb=need_tr,
        )
        if need_tr:
            pp_states.append(res[0])
            tr_embs.append(res[1])
        else:
            pp_states.append(res)

    val_info = None
    if args.auto_weights:
        vg_embs, vp_embs = [], []
        vg_df = vp_df = None
        for path, pp_st, tf in zip(args.ckpts, pp_states, tta_flags):
            gd, ge, pd_, pe = extract_for_ckpt(
                path, "val", args.splits, args.frames, device,
                args.num_workers, args.eval_clips, args.eval_trim, args.amp,
                tta_flip=tf, pp_state=pp_st,
            )
            if vg_df is None:
                vg_df, vp_df = gd, pd_
            vg_embs.append(ge)
            vp_embs.append(pe)
        weights, best_val_pw, val_single = search_auto_weights(
            vg_df, vg_embs, vp_df, vp_embs, mode=args.combine
        )
        val_info = {"best_val_pw": best_val_pw, "val_single_pw": val_single}
        print(f"Auto-weights (val pw={best_val_pw:.2f}): {[round(w, 4) for w in weights]} (singles={[round(s, 2) for s in val_single]})")
    else:
        weights = args.weights if args.weights is not None else [1.0 / len(args.ckpts)] * len(args.ckpts)
    assert len(weights) == len(args.ckpts), "So luong --weights phai bang --ckpts"

    g_embs, p_embs = [], []
    g_df = p_df = None
    for path, pp_st, tf in zip(args.ckpts, pp_states, tta_flags):
        gd, ge, pd_, pe = extract_for_ckpt(
            path, args.split, args.splits, args.frames, device,
            args.num_workers, args.eval_clips, args.eval_trim, args.amp,
            tta_flip=tf, pp_state=pp_st,
        )
        if g_df is None:
            g_df, p_df = gd, pd_
        g_embs.append(ge)
        p_embs.append(pe)

    g_comb = combine_embeddings(g_embs, weights, mode=args.combine)
    p_comb = combine_embeddings(p_embs, weights, mode=args.combine)
    hubness_pen = None
    if args.hub_norm != "none":
        tr_comb = combine_embeddings(tr_embs, weights, mode=args.combine)
        hubness_pen = fit_train_hubness(tr_comb, g_comb, mode=args.hub_norm, k=args.hub_k)
    per_cond, per_angle = rank1_openset(g_df, g_comb, p_df, p_comb, hubness_pen=hubness_pen, hub_alpha=args.hub_alpha)
    pw_cond, pw_angle = rank1_pairwise_openset(g_df, g_comb, p_df, p_comb, hubness_pen=hubness_pen, hub_alpha=args.hub_alpha)

    print(f"\n=== Ensemble ({args.combine}, weights={weights}, split={args.split}, tta_flip={args.tta_flip}, postproc={args.postproc}, hub_norm={args.hub_norm}) ===")
    print("Rank-1 (%):  " + "  ".join(f"{c.upper()} {per_cond[c]:.2f}" for c in CONDS if c in per_cond)
          + f"  | mean {per_cond['mean']:.2f}")
    print("Pairwise (%):" + "  ".join(f"{c.upper()} {pw_cond[c]:.2f}" for c in CONDS if c in pw_cond)
          + f"  | mean {pw_cond['mean']:.2f}")
    angles = sorted({ang for r in per_angle.values() for ang in r})
    print("Goc      " + " ".join(f"{a:>6d}" for a in angles))
    for c in CONDS:
        if c in per_angle:
            print(f"{c.upper():8s} " + " ".join(
                f"{per_angle[c].get(a, float('nan')):6.1f}" for a in angles))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        payload = {"ckpts": args.ckpts, "weights": weights, "combine": args.combine,
                   "split": args.split, "eval_clips": args.eval_clips,
                   "tta_flip": args.tta_flip, "tta_flip_auto": args.tta_flip_auto,
                   "tta_flags": tta_flags, "postproc": args.postproc,
                   "hub_norm": args.hub_norm, "hub_k": args.hub_k, "hub_alpha": args.hub_alpha,
                   "per_cond": per_cond, "per_angle": per_angle,
                   "pairwise_per_cond": pw_cond, "pairwise_per_angle": pw_angle}
        if val_info is not None:
            payload["val_info"] = val_info
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
