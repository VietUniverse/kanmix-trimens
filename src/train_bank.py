"""Train one bank member and save its validation / test predictions."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import (BANK, augment, derive, get_data, predict, sample_weights,
                    save_json, Net)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
            else:
                s.copy_(v)

    def copy_to(self, model):
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in self.shadow.items()})


def lr_at(step, total, base, warmup=200.0):
    if step < warmup:
        return base * step / max(warmup, 1.0)
    p = (step - warmup) / max(total - warmup, 1.0)
    return base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def run(cfg):
    t0 = time.time()
    building = int(cfg["building"])
    seed = int(cfg.get("seed", 42))
    arch = cfg.get("arch", "parallel")
    variant = cfg.get("variant", "both")
    epochs = int(cfg.get("epochs", 70))
    batch = int(cfg.get("batch", 256))
    lr = float(cfg.get("lr", 2e-4))
    wd = float(cfg.get("wd", 1e-4))
    gain = float(cfg.get("gain", 0.20))
    noise = float(cfg.get("noise", 0.08))
    offset = float(cfg.get("offset", 0.06))
    drop = float(cfg.get("drop", 0.10))
    drop_ap = float(cfg.get("drop_ap", 0.0))
    group = int(cfg.get("group", 1))
    ema_decay = float(cfg.get("ema", 0.999))
    tta = int(cfg.get("tta", 8))
    amp = bool(cfg.get("amp", True))
    train_on_all = bool(cfg.get("train_on_all", False))
    mixup = float(cfg.get("mixup", 0.0))
    loss_kind = cfg.get("loss", "norm")
    tag = cfg.get("tag", "v5")

    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")

    d = get_data(building)
    xr_tr, xr_va, xr_te = (derive(d["x_train"], "rob"), derive(d["x_val"], "rob"),
                           derive(d["x_test"], "rob"))
    ytr, yva, yte = d["y_train"], d["y_val"], d["y_test"]
    if train_on_all:
        xr_tr = np.concatenate([xr_tr, xr_va]); ytr = np.concatenate([ytr, yva])
    mean = ytr.mean(0); scale = ytr.std(0)
    ytr_n = ((ytr - mean) / scale).astype(np.float32)
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    scale_ref = scale_t.mean()

    weight = sample_weights(ytr)
    sampler = WeightedRandomSampler(torch.as_tensor(weight, dtype=torch.double),
                                    len(weight), replacement=True)

    in_dim = derive(xr_tr[:2], variant).shape[1]
    model = Net(in_dim, 520, arch=arch).to(device)
    ema = EMA(model, ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loader = DataLoader(list(range(len(xr_tr))), batch_size=batch, sampler=sampler)

    def row_rank_torch(x):
        obs = x > -0.999
        w = x.shape[1]
        xm = torch.where(obs, x, torch.full_like(x, -1e9))
        order = xm.argsort(dim=1)
        rank = torch.empty_like(x)
        ar = torch.arange(w, device=x.device, dtype=x.dtype).expand_as(x)
        rank.scatter_(1, order, ar)
        n = obs.sum(1, keepdim=True).clamp(min=1)
        vr = rank - (w - n)
        out = where = torch.where(obs, 1.9 * vr / (n - 1).clamp(min=1) - 0.95,
                                  torch.full_like(x, -1.0))
        out = torch.where(obs & (n == 1), torch.zeros_like(out), out)
        return out

    def forward_feats(x_rob_t):
        if variant == "rob":
            return x_rob_t
        with torch.no_grad():
            obs = x_rob_t > -0.999
            v = torch.where(obs, x_rob_t, torch.zeros_like(x_rob_t))
            m = v.sum(1, keepdim=True) / obs.sum(1, keepdim=True).clamp(min=1)
            rel = torch.where(obs, (x_rob_t - m).clamp(-1.0, 1.0), torch.full_like(x_rob_t, -1.0))
            rk = row_rank_torch(x_rob_t)
            sd = torch.sqrt((v * v).sum(1, keepdim=True) / obs.sum(1, keepdim=True).clamp(min=1)
                            - m * m).clamp(min=1e-3)
            zrel = torch.where(obs, ((x_rob_t - m) / sd).clamp(-1.0, 1.0), torch.full_like(x_rob_t, -1.0))
            if variant == "rel":
                return rel
            if variant == "both":
                return torch.cat([x_rob_t, rel], 1)
            if variant == "mixrel":
                return torch.cat([x_rob_t, rel], 1)
            if variant == "rank":
                return rk
            if variant == "rank_rel":
                return torch.cat([rk, rel], 1)
            if variant == "rank_rob":
                return torch.cat([rk, x_rob_t], 1)
            if variant == "zrel":
                return torch.cat([x_rob_t, zrel], 1)
            raise ValueError(variant)
        return None

    def eval_val(m):
        p = predict(m, derive(xr_va, variant), device) * scale + mean
        return float(np.linalg.norm(p - yva, axis=1).mean())

    def metric(pred, yb):
        if loss_kind == "huber":
            d = (pred - yb).abs()
            hub = torch.where(d < 0.1, 0.5 * d * d, 0.1 * (d - 0.05))
            return (torch.linalg.vector_norm((pred - yb) * scale_t, dim=1).mean() / scale_ref
                    + 0.5 * (hub.sum(1) * scale_ref).mean())
        return ((torch.linalg.vector_norm((pred - yb) * scale_t, dim=1).mean() / scale_ref)
                + 0.25 * F.mse_loss(pred, yb))

    x_t = torch.as_tensor(xr_tr, device=device)
    y_t = torch.as_tensor(ytr_n, device=device)
    total_steps = epochs * max(len(loader), 1)
    step = 0
    best = float("inf"); best_state = None; best_epoch = 0; best_kind = "raw"
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, lr)
            ids = torch.as_tensor(idx, device=device)
            xb = augment(x_t[ids], gain, noise, drop, offset, drop_ap, group)
            yb = y_t[ids]
            if mixup > 0 and len(ids) > 1:
                lam = torch.distributions.Beta(mixup, mixup).sample((len(ids), 1)).to(device)
                perm = torch.randperm(len(ids), device=device)
                xm = x_t[ids][perm]
                xb = lam * xb + (1 - lam) * xm
                yb = lam * yb + (1 - lam) * y_t[ids][perm]
            xb = forward_feats(xb)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = metric(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ema.update(model)
            step += 1
        v_raw = eval_val(model)
        ema_model = copy.deepcopy(model)
        ema.copy_to(ema_model)
        v_ema = eval_val(ema_model)
        v = min(v_raw, v_ema)
        kind = "raw" if v_raw <= v_ema else "ema"
        if v < best - 1e-4:
            best = v; best_epoch = epoch; best_kind = kind
            src = model if kind == "raw" else ema_model
            best_state = {k: t.detach().clone() for k, t in src.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f"{tag} b{building} ep{epoch:03d} val_raw={v_raw:.3f} val_ema={v_ema:.3f} "
                  f"best={best:.3f}@{best_epoch}({best_kind}) {time.time()-t0:.0f}s", flush=True)

    if train_on_all:
        best_epoch = epochs
    else:
        model.load_state_dict(best_state)
    xva = derive(xr_va, variant); xte = derive(xr_te, variant)
    pv = predict(model, xva, device) * scale + mean
    pt = predict(model, xte, device) * scale + mean

    rng = np.random.default_rng(seed * 131 + building)
    acc_v = np.zeros_like(pv); acc_t = np.zeros_like(pt)
    xva_t = torch.as_tensor(xr_va, device=device); xte_t = torch.as_tensor(xr_te, device=device)
    for i in range(tta if variant in ("rob", "rel", "both", "mixrel") else 0):
        torch.manual_seed(int(rng.integers(1 << 30)))
        av = augment(xva_t, gain, noise, drop, offset, drop_ap, group)
        at = augment(xte_t, gain, noise, drop, offset, drop_ap, group)
        if variant != "rob":
            obs = av > -0.999
            v = torch.where(obs, av, torch.zeros_like(av))
            m = v.sum(1, keepdim=True) / obs.sum(1, keepdim=True).clamp(min=1)
            rel = torch.where(obs, (av - m).clamp(-1.0, 1.0), torch.full_like(av, -1.0))
            obs2 = at > -0.999
            v2 = torch.where(obs2, at, torch.zeros_like(at))
            m2 = v2.sum(1, keepdim=True) / obs2.sum(1, keepdim=True).clamp(min=1)
            rel2 = torch.where(obs2, (at - m2).clamp(-1.0, 1.0), torch.full_like(at, -1.0))
            if variant == "rel":
                av, at = rel, rel2
            elif variant in ("both", "mixrel"):
                av, at = torch.cat([av, rel], 1), torch.cat([at, rel2], 1)
        acc_v += predict(model, av.cpu().numpy(), device) * scale + mean
        acc_t += predict(model, at.cpu().numpy(), device) * scale + mean
    pv_tta = acc_v / max(tta, 1); pt_tta = acc_t / max(tta, 1)

    ev = np.linalg.norm(pv - yva, axis=1)
    et = np.linalg.norm(pt - yte, axis=1)
    res = dict(tag=tag, building=building, seed=seed, arch=arch, variant=variant,
               best_epoch=best_epoch, best_kind=best_kind, epochs=epochs,
               val_m=float(ev.mean()), test_m=float(et.mean()),
               test_median=float(np.median(et)), test_p90=float(np.percentile(et, 90)),
               val_tta_m=float(np.linalg.norm(pv_tta - yva, axis=1).mean()),
               test_tta_m=float(np.linalg.norm(pt_tta - yte, axis=1).mean()),
               seconds=round(time.time() - t0, 1))
    print("RESULT " + json.dumps(res), flush=True)

    out = BANK / f"b{building}"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_s{seed}"
    np.savez_compressed(out / f"{stem}.npz", val_pred=pv, test_pred=pt,
                        val_pred_tta=pv_tta, test_pred_tta=pt_tta,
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
