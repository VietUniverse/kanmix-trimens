"""Train a member on 100% of a building's training data.

The v5/v7/v9 banks were all fit on the 85% location split, holding 15% out for
early stopping. For the final official-test prediction that held-out 15% is
wasted data. This trainer concatenates train+val, runs a fixed cosine schedule
with SWA over the tail epochs, and writes a fusion-compatible .npz member
(val_pred is evaluated on the original val rows only for reporting/membership).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.nn import functional as F

V9 = Path(__file__).parent
import sys
V5 = Path(r"D:\LAB\DoAnCoSo_2026\result\BSRBF_KAN_KANMixer_MG_HGNN_UJI_20261125\v5")
sys.path.insert(0, str(V5))
sys.path.insert(0, str(V9))
import common  # noqa: E402
from train_v9 import MLP, WideMLP, EMA, SWA, augment9, lr_at, build_model  # noqa: E402

BANK = V9 / "bank"


def run(cfg):
    t0 = time.time()
    b = int(cfg["building"]); seed = int(cfg.get("seed", 42))
    arch = cfg.get("arch", "parallel"); variant = cfg.get("variant", "both")
    epochs = int(cfg.get("epochs", 90)); batch = int(cfg.get("batch", 256))
    lr = float(cfg.get("lr", 1e-4)); wd = float(cfg.get("wd", 1e-4))
    gain = float(cfg.get("gain", .30)); noise = float(cfg.get("noise", .12))
    offset = float(cfg.get("offset", .10)); drop = float(cfg.get("drop", .13))
    drop_ap = float(cfg.get("drop_ap", .10)); group = int(cfg.get("group", 6))
    ap_gain = float(cfg.get("ap_gain", 0.0)); ap_offset = float(cfg.get("ap_offset", 0.0))
    mixup_a = float(cfg.get("mixup", 0.0)); consist = float(cfg.get("consist", 0.0))
    loss_kind = cfg.get("loss", "norm"); swa_frac = float(cfg.get("swa_frac", 0.7))
    phone_bal = bool(cfg.get("phone_bal", False)); tag = cfg.get("tag", "full")

    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")

    d = common.get_data(b)
    xr_tr = np.concatenate([d["x_train"], d["x_val"]]); ytr = np.concatenate([d["y_train"], d["y_val"]])
    fit_rows = np.concatenate([d["train_rows"], d["val_rows"]])
    xr_tr = common.derive(xr_tr, variant)
    xr_va = common.derive(d["x_val"], variant)
    xr_te = common.derive(d["x_test"], variant)
    yva, yte = d["y_val"], d["y_test"]
    mean = ytr.mean(0); scale = ytr.std(0)
    ytr_n = ((ytr - mean) / scale).astype(np.float32)
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    scale_ref = scale_t.mean()

    if phone_bal:
        frame, _ = common.load_csvs(common.DATA)
        pid = frame.loc[fit_rows, "PHONEID"].to_numpy()
        uniq, cnt = np.unique(pid, return_counts=True); wph = dict(zip(uniq, 1.0 / cnt))
        weight = np.array([wph[p] for p in pid])
    else:
        weight = common.sample_weights(ytr)
    sampler = WeightedRandomSampler(torch.as_tensor(weight, dtype=torch.double), len(weight), replacement=True)

    in_dim = xr_tr.shape[1]
    if arch in ("mlp", "wmlp"):
        model = (MLP(in_dim, int(cfg.get("hidden", 1024)), int(cfg.get("depth", 3)), float(cfg.get("dropout", .2)))
                 if arch == "mlp" else
                 WideMLP(in_dim, int(cfg.get("hidden", 1024)), int(cfg.get("depth", 4)), float(cfg.get("dropout", .25)))).to(device)
    else:
        model = common.Net(in_dim, 520, arch=arch).to(device)
    ema = EMA(model, float(cfg.get("ema", .997)))
    swa = SWA()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loader = DataLoader(list(range(len(xr_tr))), batch_size=batch, sampler=sampler)
    x_t = torch.as_tensor(xr_tr, device=device); y_t = torch.as_tensor(ytr_n, device=device)
    total_steps = epochs * max(len(loader), 1); step = 0
    swa_start = int(epochs * swa_frac)

    def metric(pred, yb):
        diff = (pred - yb) * scale_t
        if loss_kind == "huber":
            r = torch.linalg.vector_norm(diff, dim=1)
            return torch.where(r < 2.0, .5 * r * r, 2.0 * (r - 1.0)).mean() / scale_ref
        return torch.linalg.vector_norm(diff, dim=1).mean() / scale_ref + .25 * F.mse_loss(pred, yb)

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
                xb = lam * xb + (1 - lam) * xb[perm]; yb = lam * yb + (1 - lam) * yb[perm]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb); loss = metric(pred, yb)
                if consist > 0:
                    xb2 = augment9(x_t[ids], gain, noise, drop, offset, drop_ap, group, ap_gain, ap_offset)
                    loss = loss + consist * F.mse_loss(pred.float(), model(xb2).float())
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            ema.update(model); step += 1
        if epoch >= swa_start:
            swa.update(model)
        if epoch == 1 or epoch % 15 == 0:
            pv = common.predict(model, xr_va, device) * scale + mean
            print(f"{tag} b{b} ep{epoch:03d} val(seen)={np.linalg.norm(pv - yva, axis=1).mean():.3f} {time.time()-t0:.0f}s", flush=True)

    swa_model = copy.deepcopy(model); swa.copy_to(swa_model)
    best = swa_model
    pv = common.predict(best, xr_va, device) * scale + mean
    pt = common.predict(best, xr_te, device) * scale + mean
    ev = np.linalg.norm(pv - yva, axis=1); et = np.linalg.norm(pt - yte, axis=1)
    res = dict(tag=tag, building=b, seed=seed, arch=arch, variant=variant, epochs=epochs,
               kind="swa_full", val_m=float(ev.mean()), test_m=float(et.mean()),
               test_median=float(np.median(et)), test_p90=float(np.percentile(et, 90)),
               seconds=round(time.time() - t0, 1))
    print("RESULT " + json.dumps(res), flush=True)
    out = BANK / f"b{b}"; out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_s{seed}"
    np.savez_compressed(out / f"{stem}.npz", val_pred=pv, test_pred=pt, y_val=yva, y_test=yte)
    torch.save({"state_dict": best.state_dict(), "in_dim": in_dim, "variant": variant,
                "arch": arch, "scaler_mean": mean, "scaler_scale": scale, "cfg": cfg},
               out / f"{stem}.pt")
    (out / f"{stem}.json").write_text(json.dumps(dict(res=res, cfg=cfg), indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--json-file", required=True)
    a = ap.parse_args()
    cfgs = json.loads(Path(a.json_file).read_text(encoding="utf-8-sig"))
    for cfg in cfgs:
        run(cfg)
