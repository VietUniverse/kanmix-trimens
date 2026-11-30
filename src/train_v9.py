"""v9 trainer: adds an MLP family, working EMA and SWA, extra robust losses.

The v5/v7 bank is one model family, so member errors are strongly correlated
and fusion saturates. A BatchNorm MLP trunk gives a decorrelated member; a
correct EMA (0.995-0.998) and a SWA average over the tail epochs give a cheap
variance reduction the old 0.999 EMA never reached.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

V5 = Path(r"D:\LAB\DoAnCoSo_2026\result\BSRBF_KAN_KANMixer_MG_HGNN_UJI_20261125\v5")
V7 = Path(r"D:\LAB\DoAnCoSo_2026\result\BSRBF_KAN_KANMixer_MG_HGNN_UJI_20261125\v7")
V9 = Path(__file__).parent
sys.path.insert(0, str(V5))
sys.path.insert(0, str(V7))
import common  # noqa: E402
import common7  # noqa: E402
from common import augment, predict, sample_weights, save_json  # noqa: E402

BANK9 = V9 / "bank"


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=1024, depth=3, p=0.2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(p)]
            d = hidden
        layers += [nn.Linear(d, 2)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class WideMLP(nn.Module):
    """Residual MLP with gated AP attention, still 520-D input."""

    def __init__(self, in_dim, hidden=1024, depth=4, p=0.25, rss_dim=520):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU())
        self.att = nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
                          nn.Dropout(p)) for _ in range(depth)
        ])
        self.head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.inp(x)
        h = h * (0.5 + self.att(h))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone().double() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach().double(), alpha=1 - self.decay)
            else:
                s.copy_(v)

    def copy_to(self, model):
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in self.shadow.items()})


class SWA:
    def __init__(self):
        self.count = 0
        self.shadow = None

    @torch.no_grad()
    def update(self, model):
        state = model.state_dict()
        if self.shadow is None:
            self.shadow = {k: v.detach().clone().float() for k, v in state.items()}
        else:
            for k, v in state.items():
                self.shadow[k] += v.detach().float()
        self.count += 1

    def copy_to(self, model):
        model.load_state_dict({k: (v / self.count).to(model.state_dict()[k].dtype)
                               for k, v in self.shadow.items()})


def augment9(t, gain, noise, drop, offset, drop_ap, group, ap_gain=0.0, ap_offset=0.0):
    """Global device shift, then a per-access-point gain/offset shift.

    A new phone does not shift every AP by the same amount; chip calibration and
    antenna differences are AP-specific, which the scalar device gain cannot
    model.
    """
    out = augment(t, gain, noise, drop, offset, drop_ap, group)
    if ap_gain > 0 or ap_offset > 0:
        obs = t > -0.999
        g = 1.0 + torch.randn((1, t.shape[1]), device=t.device) * ap_gain
        o = torch.randn((1, t.shape[1]), device=t.device) * ap_offset
        out = out * g + o
        out = torch.where(obs, out.clamp(-0.95, 0.95), t)
    return out


def lr_at(step, total, base, warmup=200.0):
    if step < warmup:
        return base * step / max(warmup, 1.0)
    p = (step - warmup) / max(total - warmup, 1.0)
    return base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def build_model(arch, in_dim):
    if arch == "mlp":
        return MLP(in_dim)
    if arch == "wmlp":
        return WideMLP(in_dim)
    return common.Net(in_dim, 520, arch=arch)


def run(cfg):
    t0 = time.time()
    building = int(cfg["building"])
    seed = int(cfg.get("seed", 42))
    arch = cfg.get("arch", "mlp")
    variant = cfg.get("variant", "both")
    epochs = int(cfg.get("epochs", 50))
    batch = int(cfg.get("batch", 256))
    lr = float(cfg.get("lr", 1e-4))
    wd = float(cfg.get("wd", 1e-4))
    gain = float(cfg.get("gain", 0.28))
    noise = float(cfg.get("noise", 0.10))
    offset = float(cfg.get("offset", 0.08))
    drop = float(cfg.get("drop", 0.12))
    drop_ap = float(cfg.get("drop_ap", 0.08))
    group = int(cfg.get("group", 1))
    ema_decay = float(cfg.get("ema", 0.997))
    amp = bool(cfg.get("amp", True))
    loss_kind = cfg.get("loss", "norm")
    tag = cfg.get("tag", "v9")
    swa_frac = float(cfg.get("swa_frac", 0.75))
    hidden = int(cfg.get("hidden", 1024))
    depth = int(cfg.get("depth", 3))
    drop_p = float(cfg.get("dropout", 0.2))
    eval_ema = bool(cfg.get("eval_ema", True))
    ap_gain = float(cfg.get("ap_gain", 0.0))
    ap_offset = float(cfg.get("ap_offset", 0.0))
    consist = float(cfg.get("consist", 0.0))
    mixup_a = float(cfg.get("mixup", 0.0))

    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")

    d = common.get_data(building)
    xr_tr = common.derive(d["x_train"], variant)
    xr_va = common.derive(d["x_val"], variant)
    xr_te = common.derive(d["x_test"], variant)
    ytr, yva, yte = d["y_train"], d["y_val"], d["y_test"]
    mean = ytr.mean(0); scale = ytr.std(0)
    ytr_n = ((ytr - mean) / scale).astype(np.float32)
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    scale_ref = scale_t.mean()

    pseudo_w = float(cfg.get("pseudo_w", 0.0))
    phone_bal = bool(cfg.get("phone_bal", False))
    if phone_bal:
        train_frame, _ = common.load_csvs(common.DATA)
        pid = train_frame.loc[d["train_rows"], "PHONEID"].to_numpy()
        uniq, cnt = np.unique(pid, return_counts=True)
        wph = dict(zip(uniq, 1.0 / cnt))
        weight = np.array([wph[p] for p in pid])
    else:
        weight = sample_weights(ytr)
    sampler = WeightedRandomSampler(torch.as_tensor(weight, dtype=torch.double),
                                    len(weight), replacement=True)

    in_dim = xr_tr.shape[1]
    if arch in ("mlp", "wmlp"):
        model = MLP(in_dim, hidden, depth, drop_p) if arch == "mlp" else WideMLP(in_dim, hidden, depth, drop_p)
        model = model.to(device)
    else:
        model = common.Net(in_dim, 520, arch=arch).to(device)
    ema = EMA(model, ema_decay)
    swa = SWA()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loader = DataLoader(list(range(len(xr_tr))), batch_size=batch, sampler=sampler)

    def eval_val(m):
        p = predict(m, xr_va, device) * scale + mean
        return float(np.linalg.norm(p - yva, axis=1).mean())

    def metric(pred, yb):
        diff = (pred - yb) * scale_t
        if loss_kind == "l1":
            return (torch.linalg.vector_norm(diff, dim=1)).mean() / scale_ref
        if loss_kind == "huber":
            r = torch.linalg.vector_norm(diff, dim=1)
            hub = torch.where(r < 2.0, 0.5 * r * r, 2.0 * (r - 1.0))
            return (hub.mean() / scale_ref)
        return (torch.linalg.vector_norm(diff, dim=1).mean() / scale_ref
                + 0.25 * F.mse_loss(pred, yb))

    if pseudo_w > 0:
        ps = np.load(V9 / "pseudo_seed.npz")
        y_ps = ps[f"y_pseudo_b{building}"]
        w_train = weight / max(float(weight.mean()), 1e-9)
        weight = np.concatenate([w_train, np.full(len(y_ps), pseudo_w)])
        xr_tr = np.concatenate([xr_tr, xr_te])
        ytr_n = ((np.concatenate([ytr, y_ps]) - mean) / scale).astype(np.float32)
        sampler = WeightedRandomSampler(torch.as_tensor(weight, dtype=torch.double),
                                        len(weight), replacement=True)
        loader = DataLoader(list(range(len(xr_tr))), batch_size=batch, sampler=sampler)
    x_t = torch.as_tensor(xr_tr, device=device)
    y_t = torch.as_tensor(ytr_n, device=device)
    total_steps = epochs * max(len(loader), 1)
    step = 0
    best = float("inf"); best_state = None; best_epoch = 0; best_kind = "raw"
    swa_start = int(epochs * swa_frac)
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, lr)
            ids = torch.as_tensor(idx, device=device)
            xb = augment9(x_t[ids], gain, noise, drop, offset, drop_ap, group, ap_gain, ap_offset)
            yb = y_t[ids]
            if mixup_a > 0:
                lam = float(np.random.beta(mixup_a, mixup_a))
                perm = torch.randperm(ids.numel(), device=device)
                xb = lam * xb + (1 - lam) * xb[perm]
                yb = lam * yb + (1 - lam) * yb[perm]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                pred = model(xb)
                loss = metric(pred, yb)
                if consist > 0:
                    xb2 = augment9(x_t[ids], gain, noise, drop, offset, drop_ap, group,
                                   ap_gain, ap_offset)
                    pred2 = model(xb2)
                    loss = loss + consist * F.mse_loss(pred.float(), pred2.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ema.update(model)
            step += 1
        if epoch >= swa_start:
            swa.update(model)
        v_raw = eval_val(model)
        if eval_ema:
            ema_model = copy.deepcopy(model)
            ema.copy_to(ema_model)
            v_ema = eval_val(ema_model)
        else:
            v_ema = float("inf")
        v = min(v_raw, v_ema)
        kind = "raw" if v_raw <= v_ema else "ema"
        if v < best - 1e-4:
            best = v; best_epoch = epoch; best_kind = kind
            src = model if kind == "raw" else ema_model
            best_state = {k: t.detach().clone() for k, t in src.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f"{tag} b{building} ep{epoch:03d} val_raw={v_raw:.3f} val_ema={v_ema:.3f} "
                  f"best={best:.3f}@{best_epoch}({best_kind}) {time.time()-t0:.0f}s", flush=True)

    swa_model = copy.deepcopy(model)
    swa.copy_to(swa_model)
    v_swa = eval_val(swa_model)
    print(f"{tag} b{building} SWA({swa.count} ep) val={v_swa:.3f}", flush=True)
    if v_swa < best - 1e-4:
        best = v_swa; best_kind = "swa"; best_epoch = epochs
        best_state = {k: t.detach().clone() for k, t in swa_model.state_dict().items()}

    model.load_state_dict(best_state)
    pv = predict(model, xr_va, device) * scale + mean
    pt = predict(model, xr_te, device) * scale + mean

    ev = np.linalg.norm(pv - yva, axis=1)
    et = np.linalg.norm(pt - yte, axis=1)
    res = dict(tag=tag, building=building, seed=seed, arch=arch, variant=variant,
               best_epoch=best_epoch, best_kind=best_kind, epochs=epochs,
               val_m=float(ev.mean()), test_m=float(et.mean()),
               test_median=float(np.median(et)), test_p90=float(np.percentile(et, 90)),
               seconds=round(time.time() - t0, 1))
    print("RESULT " + json.dumps(res), flush=True)

    out = BANK9 / f"b{building}"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_s{seed}"
    np.savez_compressed(out / f"{stem}.npz", val_pred=pv, test_pred=pt,
                        y_val=yva, y_test=yte)
    torch.save({"state_dict": model.state_dict(), "in_dim": in_dim, "variant": variant,
                "arch": arch, "scaler_mean": mean, "scaler_scale": scale, "cfg": cfg},
               out / f"{stem}.pt")
    save_json(out / f"{stem}.json", dict(res=res, cfg=cfg))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-file", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cfgs = json.loads(Path(a.json_file).read_text(encoding="utf-8-sig"))
    for cfg in cfgs:
        if a.only and a.only not in cfg.get("tag", ""):
            continue
        run(cfg)





