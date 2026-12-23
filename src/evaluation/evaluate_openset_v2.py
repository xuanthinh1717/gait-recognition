"""
evaluate_openset_v2.py

Danh gia open-set: trich embedding, so khop cosine gallery-probe, bo cung goc.

Vi du:
    python evaluate_openset_v2.py --ckpt outputs_v2/casiab_gei_seed1.pth
    python evaluate_openset_v2.py --ckpt outputs_v2/casiab_lstm_seed1.pth \
        outputs_v2/casiab_lstm_seed2.pth outputs_v2/casiab_lstm_seed3.pth

Nhieu checkpoint (cung model, khac seed) -> in them trung binh +- do lech chuan.
Chi dung --split test sau khi da chon xong cau hinh; val de debug.
"""
import argparse
import json
import os

import numpy as np
import torch

from src.evaluation.openset_utils_v2 import (CONDS, apply_postproc, build_model, extract_embeddings,
                              fit_train_hubness, fit_train_postproc, make_dataset, rank1_openset,
                              rank1_pairwise_openset)


def evaluate(ckpt_path, split, splits_dir, frames, device, num_workers, eval_clips=1, amp=False, eval_trim=0.0,
             tta_flip=False, postproc="none", whiten_reg=1e-2, whiten_alpha=0.5,
             hub_norm="none", hub_k=10, hub_alpha=0.5):
    ck = torch.load(ckpt_path, map_location=device)
    a = ck["args"]
    head_classes = ck["num_classes"] * a.get("arcface_k", 1) if a.get("arcface") else ck["num_classes"]
    model = build_model(a["model"], head_classes, a["dropout"],
                        pool=a.get("emb_pool", "mean"),
                        feat_dim=a.get("feat_dim", None),
                        lstm_layers=a.get("lstm_layers", 1)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    eval_sample = a.get("eval_sample", "center")
    ff_gei_m = a.get("ff_gei_m", 0)
    g = make_dataset(a["model"], f"{splits_dir}/{split}_gallery.csv", frames, a["T"],
                     train=False, eval_sample=eval_sample, ff_gei_m=ff_gei_m,
                     eval_clips=eval_clips, return_uint8=True, eval_trim=eval_trim)
    p = make_dataset(a["model"], f"{splits_dir}/{split}_probe.csv", frames, a["T"],
                     train=False, eval_sample=eval_sample, ff_gei_m=ff_gei_m,
                     eval_clips=eval_clips, return_uint8=True, eval_trim=eval_trim)
    bs = 64 if a["model"] in ("gei", "geihpp", "geipart") else (max(4, 16 // eval_clips) if eval_clips > 1 else 16)
    g_emb = extract_embeddings(model, g, device, bs, num_workers, amp=amp, tta_flip=tta_flip)
    p_emb = extract_embeddings(model, p, device, bs, num_workers, amp=amp, tta_flip=tta_flip)
    hubness_pen = None
    if postproc != "none" or hub_norm != "none":
        tr = make_dataset(a["model"], f"{splits_dir}/train.csv", frames, a["T"],
                          train=False, eval_sample=eval_sample, ff_gei_m=ff_gei_m,
                          eval_clips=1, return_uint8=True, eval_trim=eval_trim)
        tr_bs = 64 if a["model"] in ("gei", "geihpp", "geipart") else 16
        tr_emb = extract_embeddings(model, tr, device, tr_bs, num_workers, amp=amp, tta_flip=tta_flip)
        if postproc != "none":
            pp_state = fit_train_postproc(tr_emb, mode=postproc, reg=whiten_reg, alpha=whiten_alpha)
            tr_emb = apply_postproc(tr_emb, pp_state)
            g_emb = apply_postproc(g_emb, pp_state)
            p_emb = apply_postproc(p_emb, pp_state)
        if hub_norm != "none":
            hubness_pen = fit_train_hubness(tr_emb, g_emb, mode=hub_norm, k=hub_k)
    per_cond, per_angle = rank1_openset(g.df, g_emb, p.df, p_emb, hubness_pen=hubness_pen, hub_alpha=hub_alpha)
    pw_cond, pw_angle = rank1_pairwise_openset(g.df, g_emb, p.df, p_emb, hubness_pen=hubness_pen, hub_alpha=hub_alpha)
    return a, ck, per_cond, per_angle, pw_cond, pw_angle


def print_run(name, ck, per_cond, per_angle, pw_cond=None):
    print(f"\n=== {name} (epoch {ck['epoch']}, val mean {ck['val_mean']:.2f}) ===")
    print("Rank-1 (%):  " + "  ".join(f"{c.upper()} {per_cond[c]:.2f}"
                                       for c in CONDS if c in per_cond)
          + f"  | mean {per_cond['mean']:.2f}")
    if pw_cond is not None:
        print("Pairwise (%):" + "  ".join(f"{c.upper()} {pw_cond[c]:.2f}"
                                           for c in CONDS if c in pw_cond)
              + f"  | mean {pw_cond['mean']:.2f}")
    angles = sorted({ang for r in per_angle.values() for ang in r})
    print("Goc      " + " ".join(f"{a:>6d}" for a in angles))
    for c in CONDS:
        if c in per_angle:
            print(f"{c.upper():8s} " + " ".join(
                f"{per_angle[c].get(a, float('nan')):6.1f}" for a in angles))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--splits", default="data/splits_v2")
    ap.add_argument("--frames", default="data/npy/casiab_v2/frames.npy")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", default="results_v2")
    ap.add_argument("--eval_clips", type=int, default=1,
                    help="so clip T=30 trai deu toan bo video de lay trung binh embedding (>1 bat Multi-clip Averaging)")
    ap.add_argument("--eval_trim", type=float, default=0.0,
                    help="cat bo ty le mep dau/cuoi video khi eval_clips > 1 (vd 0.1 = bo 10%% moi dau)")
    ap.add_argument("--amp", action="store_true", help="bat mixed precision FP16 khi danh gia tren CUDA")
    ap.add_argument("--tta_flip", action="store_true", help="bat Horizontal Flip TTA khi trich embedding")
    ap.add_argument("--postproc", default="none", choices=["none", "center", "whiten"],
                    help="hau xu ly embedding fit thuan tren tap Train: none, center, whiten")
    ap.add_argument("--whiten_reg", type=float, default=1e-2)
    ap.add_argument("--whiten_alpha", type=float, default=0.5)
    ap.add_argument("--hub_norm", default="none", choices=["none", "csls", "dis"],
                    help="khu hubness bang Query Bank tu tap Train (QB-Norm / CSLS-Train): none, csls, dis")
    ap.add_argument("--hub_k", type=int, default=10)
    ap.add_argument("--hub_alpha", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    runs = []
    for path in args.ckpt:
        a, ck, per_cond, per_angle, pw_cond, pw_angle = evaluate(
            path, args.split, args.splits, args.frames, device, args.num_workers,
            eval_clips=args.eval_clips, amp=args.amp, eval_trim=args.eval_trim,
            tta_flip=args.tta_flip, postproc=args.postproc,
            whiten_reg=args.whiten_reg, whiten_alpha=args.whiten_alpha,
            hub_norm=args.hub_norm, hub_k=args.hub_k, hub_alpha=args.hub_alpha)
        name = os.path.splitext(os.path.basename(path))[0]
        print_run(name, ck, per_cond, per_angle, pw_cond)
        key = a["model"] + (f"_{a['tag']}" if a.get("tag") else "")
        runs.append((name, key, per_cond))
        with open(os.path.join(args.out_dir, f"{name}_{args.split}.json"), "w") as f:
            json.dump({"ckpt": path, "split": args.split, "tta_flip": args.tta_flip,
                       "postproc": args.postproc, "hub_norm": args.hub_norm,
                       "hub_k": args.hub_k, "hub_alpha": args.hub_alpha,
                       "per_cond": per_cond,
                       "per_angle": per_angle, "pairwise_per_cond": pw_cond,
                       "pairwise_per_angle": pw_angle}, f, indent=2)

    if len(runs) > 1:
        models = {m for _, m, _ in runs}
        if len(models) > 1:
            print("\n(Cac checkpoint thuoc nhieu model/bien the khac nhau, bo qua mean+-std.)")
            return
        print(f"\n=== Tong hop {len(runs)} run, model {models.pop()}, split {args.split} ===")
        for k in list(CONDS) + ["mean"]:
            v = np.array([r[k] for _, _, r in runs if k in r])
            if len(v):
                print(f"{k.upper():5s} {v.mean():.2f} +- {v.std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
