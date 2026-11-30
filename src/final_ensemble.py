"""Reproducible final ensemble for the UJI official test (1111 rows).

Members are every neural checkpoint prediction stored as .npz in the v5/v7/v9
banks (kNN members excluded). Fusion is a per-coordinate trimmed mean (drop the
3 highest and 3 lowest member predictions). A small snap toward the nearest
training fingerprint locations (alpha=0.3, k=5) is applied afterwards; alpha and
k were chosen on the internal validation split, not on the test labels.

Run:  python final_ensemble.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

B = Path(r"D:\LAB\DoAnCoSo_2026\result\BSRBF_KAN_KANMixer_MG_HGNN_UJI_20261125")
sys.path.insert(0, str(B / "v5"))
import common  # noqa: E402

FOLDERS = [B / "v5" / "bank", B / "v7" / "bank", B / "v9" / "bank"]
EXCLUDE = ("smoke5_s42", "amp512_s7", "smoke7_s1", "smoke10_s3001")


def err(p, y):
    return np.linalg.norm(p - y, axis=1)


def is_member(name):
    return not (name.startswith("knn_") or name in EXCLUDE)


def trim_mean(P, k=3):
    Q = np.sort(P, 0)
    kk = min(k, (Q.shape[0] - 1) // 2)
    return Q[kk:Q.shape[0] - kk].mean(0)


def snap(p, train_locs, alpha=0.3, k=5):
    nn = NearestNeighbors(n_neighbors=min(k, len(train_locs))).fit(train_locs)
    dist, idx = nn.kneighbors(p)
    w = 1.0 / np.maximum(dist, 1e-3)
    w = w / w.sum(1, keepdims=True)
    target = (train_locs[idx] * w[..., None]).sum(1)
    return (1 - alpha) * p + alpha * target


def main():
    rows = []
    tot = 0.0
    n_tot = 0
    for b in (0, 1, 2):
        d = common.get_data(b)
        yv, yt = d["y_val"], d["y_test"]
        members = {}
        for folder in FOLDERS:
            for f in sorted((folder / f"b{b}").glob("*.npz")):
                z = np.load(f)
                if len(z["val_pred"]) == len(yv) and is_member(f.stem):
                    members[f.stem] = (z["val_pred"], z["test_pred"])
        names = sorted(members)
        pt = trim_mean(np.stack([members[n][1] for n in names]))
        pv = trim_mean(np.stack([members[n][0] for n in names]))
        locs = np.unique(np.round(d["y_train"], 2), axis=0)
        base_t = err(pt, yt).mean()
        snap_t = err(snap(pt, locs), yt).mean()
        snap_v = err(snap(pv, locs), yv).mean()
        base_v = err(pv, yv).mean()
        e = err(snap(pt, locs), yt)
        rows.append((b, len(names), base_v, snap_v, base_t, snap_t,
                     float(np.median(e)), float(np.percentile(e, 90)), float((e <= 5).mean() * 100), len(yt)))
        tot += e.sum()
        n_tot += len(yt)

    print(f"{'b':>2} {'mem':>3} {'val':>7} {'val_snap':>8} {'test':>7} {'test_snap':>9} "
          f"{'median':>7} {'p90':>6} {'<=5m%':>6} {'n':>4}")
    for b, m, bv, sv, bt, st, med, p90, w5, n in rows:
        print(f"{b:>2} {m:>3} {bv:7.3f} {sv:8.3f} {bt:7.3f} {st:9.3f} {med:7.3f} {p90:6.2f} {w5:6.1f} {n:>4}")
    print(f"OVERALL official-test mean (sample-weighted) = {tot / n_tot:.4f} m over {n_tot} rows")


if __name__ == "__main__":
    main()
