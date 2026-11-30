"""Shared utilities for the v5 UJI improvement bank.

Keeps the split/preprocessing identical to the reported baseline
(rss_ap_robust, location split, val_size 0.15, seed 42) so every member
is comparable with the 7.469 m reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

ROOT = Path(r"D:\LAB\DoAnCoSo_2026")
REPO = ROOT / "ips-research"
OUT = ROOT / "result" / "BSRBF_KAN_KANMixer_MG_HGNN_UJI_20261125"
DATA = ROOT / "data" / "ujiindoorloc (1)" / "UJIndoorLoc"
V5 = OUT / "v5"
CACHE = V5 / "cache"
BANK = V5 / "bank"
sys.path.insert(0, str(REPO / "src"))

from ips.data.uji import load_csvs, make_building_data  # noqa: E402
from ips.algorithms.kan_layers import KANBackbone  # noqa: E402
from ips.algorithms.kan_mixer_e2e import DirectKANMixer  # noqa: E402

PRE = {"min_observations": 30, "lower_quantile": 10.0, "upper_quantile": 90.0,
       "min_unique_values": 3, "min_std_db": 1.0, "mask_low_information": True}


def get_data(building: int):
    """Load (and cache) the fixed split for one building."""
    path = CACHE / f"b{building}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    train_frame, test_frame = load_csvs(DATA)
    d = make_building_data(train_frame, test_frame, building, 0.15, 42,
                           "rss_ap_robust", PRE, "location")
    arrays = dict(
        x_train=d.x_train, y_train=d.y_train,
        x_val=d.x_val, y_val=d.y_val,
        x_test=d.x_test, y_test=d.y_test,
        train_rows=d.train_rows, val_rows=d.val_rows, test_rows=d.test_rows,
    )
    np.savez_compressed(path, **arrays)
    return arrays


def row_relative(x):
    obs = x > -0.999
    v = np.where(obs, x, 0.0)
    c = np.maximum(obs.sum(1, keepdims=True), 1)
    m = v.sum(1, keepdims=True) / c
    return np.where(obs, np.clip(x - m, -1.0, 1.0), -1.0).astype(np.float32)


def row_rank(x):
    out = np.full(x.shape, -1.0, dtype=np.float32)
    for i in range(len(x)):
        idx = np.flatnonzero(x[i] > -0.999)
        n = len(idx)
        if n == 0:
            continue
        if n == 1:
            out[i, idx[0]] = 0.0
            continue
        r = rankdata(x[i, idx], method="average")
        out[i, idx] = 1.9 * (r - 1.0) / (n - 1.0) - 0.95
    return out


def row_zrel(x):
    obs = x > -0.999
    v = np.where(obs, x, 0.0)
    c = np.maximum(obs.sum(1, keepdims=True), 1)
    m = v.sum(1, keepdims=True) / c
    sd = np.sqrt(np.maximum((v * v).sum(1, keepdims=True) / c - m * m, 1e-6))
    return np.where(obs, np.clip((x - m) / sd, -1.0, 1.0), -1.0).astype(np.float32)


def derive(x_rob, variant):
    if variant == "rob":
        return x_rob
    if variant == "rel":
        return row_relative(x_rob)
    if variant == "rank":
        return row_rank(x_rob)
    if variant == "both":
        return np.concatenate([x_rob, row_relative(x_rob)], 1)
    if variant == "rank_rel":
        return np.concatenate([row_rank(x_rob), row_relative(x_rob)], 1)
    if variant == "rank_rob":
        return np.concatenate([row_rank(x_rob), x_rob], 1)
    if variant == "zrel":
        return np.concatenate([x_rob, row_zrel(x_rob)], 1)
    raise ValueError(variant)


class Net(nn.Module):
    """parallel | mixer | kan with the same heads used by the baseline."""

    def __init__(self, kan_dim, rss_dim=520, arch="parallel"):
        super().__init__()
        self.arch = arch
        self.mixer = DirectKANMixer(rss_dim, tokens=32, channels=16, blocks=2)
        nn.init.zeros_(self.mixer.head[-1].weight)
        nn.init.zeros_(self.mixer.head[-1].bias)
        if arch == "parallel":
            self.kan = KANBackbone(kan_dim, "bsrbf_kan")
            self.fusion_logit = nn.Parameter(torch.tensor(-1.0))
        elif arch == "mixer":
            self.kan = None
        elif arch == "kan":
            self.kan = KANBackbone(kan_dim, "bsrbf_kan")
            self.mixer = None
        else:
            raise ValueError(arch)

    def forward(self, x):
        if self.arch == "kan":
            return self.kan(x)
        if self.arch == "mixer":
            return self.mixer(x[:, :520])
        return self.kan(x) + torch.sigmoid(self.fusion_logit) * self.mixer(x[:, :520])


@torch.no_grad()
def predict(model, x, device, batch=1024):
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        out.append(model(torch.as_tensor(x[s:s + batch], device=device)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def augment(t, gain, noise, drop, offset, drop_ap, group=1):
    """Device-shift augmentation on the normalised robust RSS tensor.

    ``group`` > 1 shares the gain/offset draw across pseudo-device groups,
    mimicking a phone that contributes many correlated scans.
    """
    obs = t > -0.999
    if group and int(group) > 1:
        ids = torch.randint(0, max(1, t.shape[0] // int(group)), (t.shape[0],), device=t.device)
        gg = torch.randn((int(ids.max()) + 1, 1), device=t.device) * gain + 1.0
        oo = torch.randn((int(ids.max()) + 1, 1), device=t.device) * offset
        g, o = gg[ids], oo[ids]
    else:
        g = torch.randn((t.shape[0], 1), device=t.device) * gain + 1.0
        o = torch.randn((t.shape[0], 1), device=t.device) * offset
    n = torch.randn_like(t) * noise
    out = t * g + n + o
    out = torch.where(obs, out.clamp(-0.95, 0.95), t)
    d = (torch.rand_like(t) < drop) & obs
    out = torch.where(d, torch.full_like(out, -1.0), out)
    if drop_ap > 0:
        d2 = (torch.rand_like(t) < drop_ap) & obs
        out = torch.where(d2, torch.full_like(out, -1.0), out)
    return out


def sample_weights(y, floor=None):
    """Inverse location density weights (usable with WeightedRandomSampler)."""
    keys = np.round(y, 1)
    if floor is not None:
        keys = np.concatenate([np.asarray(floor)[:, None], keys], 1)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return 1.0 / counts[inv]


def error_stats(pred, y):
    e = np.linalg.norm(pred - y, axis=1)
    return dict(mean=float(e.mean()), median=float(np.median(e)),
                p90=float(np.percentile(e, 90)), within5=float((e <= 5).mean() * 100), n=int(len(e)))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
