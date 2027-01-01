"""
create_split_v2_74.py

Gop train (64 nguoi) + val (10 nguoi) tu data/splits_v2 -> data/splits_v2_74 (74 train / 50 test,
chuan OpenGait CASIA-B LT), giu nguyen data/splits_v2 goc va bao dam 0 overlap voi tap test.
"""
import json
import os
import shutil
import pandas as pd

SRC = "data/splits_v2"
DST = "data/splits_v2_74"


def main():
    os.makedirs(DST, exist_ok=True)
    tr = pd.read_csv(os.path.join(SRC, "train.csv"))
    vg = pd.read_csv(os.path.join(SRC, "val_gallery.csv"))
    vp = pd.read_csv(os.path.join(SRC, "val_probe.csv"))
    tg = pd.read_csv(os.path.join(SRC, "test_gallery.csv"))
    tp = pd.read_csv(os.path.join(SRC, "test_probe.csv"))
    info = json.load(open(os.path.join(SRC, "split_info.json"), "r", encoding="utf-8"))

    val_subjects = sorted(int(s) for s in set(vg["subject"]).union(set(vp["subject"])))
    assert len(val_subjects) == 10, f"Expected 10 val subjects, got {len(val_subjects)}"
    val_map = {s: 64 + i for i, s in enumerate(val_subjects)}

    vg = vg.copy()
    vp = vp.copy()
    vg["label"] = vg["subject"].map(val_map).astype(int)
    vp["label"] = vp["subject"].map(val_map).astype(int)

    merged = pd.concat([tr, vg, vp], ignore_index=True)

    # Strict integrity checks
    assert len(merged) == 8107, f"Expected 8107 merged rows, got {len(merged)}"
    assert merged["subject"].nunique() == 74, f"Expected 74 subjects, got {merged['subject'].nunique()}"
    assert set(int(x) for x in merged["label"].unique()) == set(range(74)), "Labels must be contiguous 0..73"
    dups = merged.duplicated(subset=["subject", "cond", "seq", "angle"]).sum()
    assert dups == 0, f"Found {dups} duplicate (subject, cond, seq, angle) rows!"
    tr_subjs = set(int(s) for s in merged["subject"].unique())
    tg_subjs = set(int(s) for s in tg["subject"].unique())
    tp_subjs = set(int(s) for s in tp["subject"].unique())
    assert tr_subjs.isdisjoint(tg_subjs) and tr_subjs.isdisjoint(tp_subjs), "Leakage into test split!"

    merged.to_csv(os.path.join(DST, "train.csv"), index=False)
    shutil.copy2(os.path.join(SRC, "test_gallery.csv"), os.path.join(DST, "test_gallery.csv"))
    shutil.copy2(os.path.join(SRC, "test_probe.csv"), os.path.join(DST, "test_probe.csv"))

    out_info = dict(info)
    out_info["num_train_classes"] = 74
    out_info["train_subjects"] = sorted(tr_subjs)
    out_info["val_subjects"] = []
    out_info["test_subjects"] = sorted(tg_subjs)
    out_info["source_split"] = SRC
    out_info["note"] = "Merged train (64) + val (10) -> 74 train subjects (CASIA-B LT), 0 overlap with 50 test subjects."
    with open(os.path.join(DST, "split_info.json"), "w", encoding="utf-8") as f:
        json.dump(out_info, f, indent=2)

    print(f"OK: {DST} | train={len(merged)} rows, {len(tr_subjs)} subjects (labels 0..73), "
          f"test_gallery={len(tg)} ({len(tg_subjs)} subj), test_probe={len(tp)} ({len(tp_subjs)} subj), "
          f"dups={dups}, test_overlap=0")


if __name__ == "__main__":
    main()
