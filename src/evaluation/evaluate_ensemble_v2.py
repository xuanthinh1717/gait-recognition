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
    CONDS, _l2norm, build_model, extract_embeddings, make_dataset, rank1_openset, rank1_pairwise_openset,
)


def extract_for_ckpt(ckpt_path, split, splits_dir, frames, device, num_workers,
                     eval_clips=5, eval_trim=0.0, amp=False):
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
    g_emb = _l2norm(extract_embeddings(model, g, device, bs, num_workers, amp=amp))
    p_emb = _l2norm(extract_embeddings(model, p, device, bs, num_workers, amp=amp))
    return g.df, g_emb, p.df, p_emb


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
    ap.add_argument("--out", default="", help="duong dan luu ket qua JSON (tuy chon)")
    args = ap.parse_args()

    weights = args.weights if args.weights is not None else [1.0 / len(args.ckpts)] * len(args.ckpts)
    assert len(weights) == len(args.ckpts), "So luong --weights phai bang --ckpts"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g_embs, p_embs = [], []
    g_df = p_df = None
    for path in args.ckpts:
        gd, ge, pd_, pe = extract_for_ckpt(
            path, args.split, args.splits, args.frames, device,
            args.num_workers, args.eval_clips, args.eval_trim, args.amp,
        )
        if g_df is None:
            g_df, p_df = gd, pd_
        g_embs.append(ge)
        p_embs.append(pe)

    g_comb = combine_embeddings(g_embs, weights, mode=args.combine)
    p_comb = combine_embeddings(p_embs, weights, mode=args.combine)
    per_cond, per_angle = rank1_openset(g_df, g_comb, p_df, p_comb)
    pw_cond, pw_angle = rank1_pairwise_openset(g_df, g_comb, p_df, p_comb)

    print(f"\n=== Ensemble ({args.combine}, weights={weights}, split={args.split}) ===")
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
        with open(args.out, "w") as f:
            json.dump({"ckpts": args.ckpts, "weights": weights, "combine": args.combine,
                       "split": args.split, "eval_clips": args.eval_clips,
                       "per_cond": per_cond, "per_angle": per_angle,
                       "pairwise_per_cond": pw_cond, "pairwise_per_angle": pw_angle}, f, indent=2)


if __name__ == "__main__":
    main()
