"""Unified Fine-Tuning, Zero-Shot Transfer & Calibration Harness for ALL 8 Raw-EEG Foundation Encoders
on the EXACT Zero-Leakage VeriEEG v3 9-Dataset Benchmark (`data/route2_v3/raw_cache/`).

Supports: eegnet, biot, eegpt, labram, cbramod, reve, luna, codebrain.
Trains one task-specific model per in-domain task (TUSZ, HMC, TUAB, TUEV, EEGMAT, ADFTD) using strict
90%/10% patient-disjoint early stopping, evaluates ALL 3 unseen external zero-shot hospitals
(CHB-MIT & Siena via TUSZ model; SleepEDF 2-ch via HMC model), AND records full softmax calibration
metrics (AUROC, ECE raw & temp-scaled, AURC, SelAcc@80%) for head-to-head comparison with VeriEEG v3!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2", "baselines"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

import train_eeg_fm as fm
from eval_calibration_v3 import _auroc, _aurc_continuous, _ece, _temp_scale_cv

CACHE_DIR = os.path.join(REPO_ROOT, "data", "route2_v3", "raw_cache")
OUT_DIR_DEF = os.path.join(REPO_ROOT, "outputs", "route2_v3", "baselines_raw_fm")

TASK_N_CLASSES = {"tusz": 2, "hmc": 5, "tuab": 2, "tuev": 6, "eegmat": 2, "adftd": 3}


class BIOTWrapperFlex(nn.Module):
    """BIOT wrapper supporting arbitrary window length (5s=1000, 10s=2000, 30s=6000) cleanly."""

    def __init__(self, n_chans_in: int, n_times: int, n_classes: int, n_subtypes: int = 0):
        super().__init__()
        import braindecode.models as bm
        self.need_proj = (n_chans_in != 18)
        self.proj = nn.Conv1d(n_chans_in, 18, kernel_size=1) if self.need_proj else nn.Identity()
        self.n_chans_in = n_chans_in
        self.backbone = bm.BIOT.from_pretrained(
            os.path.join(fm.FM_WEIGHTS, "biot-pretrained-six-datasets-18chs"),
            n_outputs=n_classes, n_chans=18, n_times=n_times, return_feature=True,
        )
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.1), nn.Linear(256, n_classes))
        self.sub_head = nn.Linear(256, n_subtypes) if n_subtypes > 0 else None

    def encode(self, x: torch.Tensor, ch_names: Optional[List[str]] = None) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = x.float()
            if self.need_proj:
                if x.shape[1] < self.n_chans_in:
                    rep = (self.n_chans_in + x.shape[1] - 1) // x.shape[1]
                    x = x.repeat(1, rep, 1)[:, : self.n_chans_in, :]
                elif x.shape[1] > self.n_chans_in:
                    x = x[:, : self.n_chans_in, :]
                x = self.proj(x)
            _, feat = self.backbone(x)
        return feat

    def forward(self, x: torch.Tensor, ch_names: Optional[List[str]] = None):
        feat = self.encode(x, ch_names)
        logits = self.head(feat)
        if self.sub_head is not None:
            return logits, self.sub_head(feat)
        return logits


def build_model_v3(model_name: str, n_chans: int, n_times: int, ch_names: List[str], n_classes: int, n_subtypes: int = 0):
    if model_name == "biot":
        return BIOTWrapperFlex(n_chans, n_times, n_classes, n_subtypes)
    return fm.build_model(model_name, n_chans, n_times, ch_names, n_classes, n_subtypes)


def eval_with_probs(model: nn.Module, X: np.ndarray, y: np.ndarray, ch_names: List[str],
                    n_classes: int, device: torch.device, batch_size: int = 128,
                    seizure_types: Optional[np.ndarray] = None):
    model.eval()
    probs_all, sub_preds = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb, ch_names)
            if isinstance(out, tuple):
                logits, sub_logits = out
                sub_preds.append(sub_logits.argmax(dim=-1).cpu().numpy())
            else:
                logits = out
            probs_all.append(F.softmax(logits.float(), dim=-1).cpu().numpy())

    probs = np.concatenate(probs_all, axis=0)
    y_pred = np.argmax(probs, axis=1)
    bacc = fm.balanced_accuracy(y, y_pred, n_classes)
    acc = 100.0 * float(np.mean(y_pred == y))
    corr = (y_pred == y).astype(np.float64)
    conf = np.max(probs, axis=1).astype(np.float64)
    cal_p = _temp_scale_cv(corr, conf, n_folds=5)
    aurc, e_aurc, cov_pts = _aurc_continuous(corr, conf)

    res = {
        "bAcc": round(bacc, 2), "acc": round(acc, 2), "n": int(len(y)),
        "cal": {
            "auroc": round(_auroc(corr, conf), 4),
            "ece_raw": round(_ece(corr, conf), 4),
            "ece_temp_scaled": round(_ece(corr, cal_p), 4),
            "aurc_pct": round(aurc * 100, 2),
            "e_aurc_pct": round(e_aurc * 100, 2),
            "cov_80": cov_pts["cov_80"],
        },
    }
    if n_classes == 2:
        tp = int(np.sum((y == 1) & (y_pred == 1)))
        tn = int(np.sum((y == 0) & (y_pred == 0)))
        fp = int(np.sum((y == 0) & (y_pred == 1)))
        fn = int(np.sum((y == 1) & (y_pred == 0)))
        res["sens"] = round(100.0 * tp / max(1, tp + fn), 2)
        res["spec"] = round(100.0 * tn / max(1, tn + fp), 2)
        if seizure_types is not None and sub_preds:
            sp = np.concatenate(sub_preds)
            tpm = (y == 1) & (y_pred == 1) & (seizure_types >= 0)
            res["type_acc_cond"] = round(100.0 * float(np.mean(sp[tpm] == seizure_types[tpm])), 2) if np.any(tpm) else 0.0
    if n_classes == 5:
        names = ["W", "N1", "N2", "N3", "REM"]
        per_cls = {nm: round(100.0 * float(np.mean(y_pred[y == c] == c)), 2) for c, nm in enumerate(names) if np.any(y == c)}
        res["per_class_recall"] = per_cls
        res["bAcc_4cls"] = round(float(np.mean([per_cls[nm] for nm in ["W", "N1", "N2", "N3"] if nm in per_cls])), 2)
    return res, corr, conf


def train_and_eval_v3(model_name: str, task: str, device: torch.device, epochs: int, batch_size: int,
                      lr_backbone: float, lr_head: float, seed: int):
    fm.set_seed(seed)
    t0 = time.time()
    X_tr = np.load(os.path.join(CACHE_DIR, f"{task}_train_X.npy"))
    m_tr = json.load(open(os.path.join(CACHE_DIR, f"{task}_train_meta.json")))
    X_te = np.load(os.path.join(CACHE_DIR, f"{task}_test_X.npy"))
    m_te = json.load(open(os.path.join(CACHE_DIR, f"{task}_test_meta.json")))

    y_tr = np.array(m_tr["y"], dtype=np.int64)
    y_te = np.array(m_te["y"], dtype=np.int64)
    st_tr = np.array(m_tr["seizure_type"], dtype=np.int64)
    st_te = np.array(m_te["seizure_type"], dtype=np.int64)
    ch_names = list(m_tr["ch_names"])

    if model_name == "biot" and X_tr.shape[1] == 19:
        X_tr, X_te = fm.to_tcp18(X_tr), fm.to_tcp18(X_te)
        ch_names = [f"{a}-{b}" for a, b in fm.TCP18_PAIRS]

    nmode = fm.norm_mode_for(model_name)
    X_tr = fm.normalize_eeg(X_tr, nmode)
    X_te = fm.normalize_eeg(X_te, nmode)

    tr_idx, va_idx = fm.patient_split(m_tr["patient"], val_frac=0.10, seed=seed)
    n_classes = TASK_N_CLASSES[task]
    n_subtypes = 5 if task == "tusz" else 0

    # Inverse-frequency class weights for imbalanced TUEV (so rare spsw gets equal training weight!)
    cls_cnt = np.bincount(y_tr[tr_idx], minlength=n_classes).astype(np.float32)
    cls_w = (cls_cnt.sum() / np.maximum(cls_cnt * n_classes, 1.0)) if task == "tuev" else np.ones(n_classes, dtype=np.float32)
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device)

    model = build_model_v3(model_name, X_tr.shape[1], X_tr.shape[2], ch_names, n_classes, n_subtypes).to(device)
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and ("head" in n or "attn_pool" in n or "proj" in n)]
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": bb_params, "lr": lr_backbone}, {"params": head_params, "lr": lr_head}], weight_decay=1e-2)

    ds_tr = TensorDataset(torch.from_numpy(X_tr[tr_idx]), torch.from_numpy(y_tr[tr_idx]), torch.from_numpy(st_tr[tr_idx]))
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    total_steps = epochs * len(loader_tr)
    warmup = max(1, int(0.08 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))
    )

    best_val, best_state, no_imp = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for xb, yb, sb in loader_tr:
            xb, yb, sb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), sb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb, ch_names)
                if isinstance(out, tuple):
                    logits, sub_logits = out
                    loss = F.cross_entropy(logits, yb, weight=cls_w_t)
                    sm = (sb >= 0)
                    if torch.any(sm):
                        loss = loss + 0.35 * F.cross_entropy(sub_logits[sm], sb[sm])
                else:
                    loss = F.cross_entropy(out, yb, weight=cls_w_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())

        va_m, _, _ = eval_with_probs(model, X_tr[va_idx], y_tr[va_idx], ch_names, n_classes, device, batch_size=batch_size * 2)
        if va_m["bAcc"] > best_val:
            best_val = va_m["bAcc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if ep in (1, 5, 10, epochs) or no_imp == 0:
            print(f"  [{model_name}:{task}] ep={ep:2d}/{epochs} loss={loss_sum/len(loader_tr):.4f} val_bAcc={va_m['bAcc']:.2f}% (best={best_val:.2f}%)", flush=True)
        if no_imp >= 5:
            break

    model.load_state_dict(best_state)
    te_m, corr, conf = eval_with_probs(model, X_te, y_te, ch_names, n_classes, device, batch_size=batch_size * 2,
                                       seizure_types=(st_te if task == "tusz" else None))
    te_m["best_val_bAcc"] = round(best_val, 2)
    te_m["elapsed_s"] = round(time.time() - t0, 1)
    results = {task: te_m}
    cal_items = [(task, corr, conf)]

    # Zero-shot transfers
    if task == "tusz":
        for zt in ("chbmit", "siena"):
            zp = os.path.join(CACHE_DIR, f"{zt}_test_X.npy")
            if not os.path.exists(zp):
                continue
            Xz = np.load(zp)
            mz = json.load(open(os.path.join(CACHE_DIR, f"{zt}_test_meta.json")))
            z_chs = list(mz["ch_names"])
            if model_name == "biot" and Xz.shape[1] == 19:
                Xz = fm.to_tcp18(Xz)
                z_chs = [f"{a}-{b}" for a, b in fm.TCP18_PAIRS]
            Xz = fm.normalize_eeg(Xz, nmode)
            yz = np.array(mz["y"], dtype=np.int64)
            zm, zc, zf = eval_with_probs(model, Xz, yz, z_chs, 2, device, batch_size=128)
            results[zt] = zm
            cal_items.append((zt, zc, zf))
            print(f"  [{model_name}:{zt} 0-shot] bAcc={zm['bAcc']:.2f}% (sens={zm['sens']:.1f}%, spec={zm['spec']:.1f}%) | Cal-AUROC={zm['cal']['auroc']:.4f}", flush=True)
    elif task == "hmc":
        zp = os.path.join(CACHE_DIR, "sleepedf_test_X.npy")
        if os.path.exists(zp):
            Xz = np.load(zp)
            mz = json.load(open(os.path.join(CACHE_DIR, "sleepedf_test_meta.json")))
            z_chs = list(mz["ch_names"])
            # For fixed-channel non-coordinate models that expect 4 ch, pad/tile cleanly inside wrapper
            Xz = fm.normalize_eeg(Xz, nmode)
            yz = np.array(mz["y"], dtype=np.int64)
            zm, zc, zf = eval_with_probs(model, Xz, yz, z_chs, 5, device, batch_size=64)
            results["sleepedf"] = zm
            cal_items.append(("sleepedf", zc, zf))
            print(f"  [{model_name}:sleepedf 0-shot] 5cls bAcc={zm['bAcc']:.2f}% | Cal-AUROC={zm['cal']['auroc']:.4f}", flush=True)

    return results, cal_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["eegnet", "biot", "labram", "cbramod", "reve", "eegpt", "codebrain", "luna"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=OUT_DIR_DEF)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{a.gpu}")
    print(f"=== Running v3 {a.model} on GPU {a.gpu} ===", flush=True)

    summary = {"model": a.model, "seed": a.seed}
    all_corr, all_conf = [], []
    zs_corr, zs_conf = [], []
    for task in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd"):
        bs = min(a.batch_size, 32) if (a.model in ("reve", "luna") and task == "hmc") else a.batch_size
        res, citems = train_and_eval_v3(a.model, task, device, a.epochs, bs, a.lr_backbone, a.lr_head, a.seed)
        summary.update(res)
        for tn, cc, cf in citems:
            all_corr.append(cc)
            all_conf.append(cf)
            if tn in ("chbmit", "siena", "sleepedf"):
                zs_corr.append(cc)
                zs_conf.append(cf)

    indom = [summary[t]["bAcc"] for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd")]
    zshot = [summary[t]["bAcc"] for t in ("chbmit", "siena", "sleepedf") if t in summary]
    legacy4 = [summary[t]["bAcc"] for t in ("tusz", "hmc", "tuab", "chbmit") if t in summary]
    summary["mean_indomain_6"] = round(float(np.mean(indom)), 2)
    summary["mean_zeroshot_3"] = round(float(np.mean(zshot)), 2) if zshot else 0.0
    summary["mean_all_9"] = round(float(np.mean(indom + zshot)), 2)
    summary["mean_legacy_4"] = round(float(np.mean(legacy4)), 2)

    ac, af = np.concatenate(all_corr), np.concatenate(all_conf)
    acal = _temp_scale_cv(ac, af, n_folds=5)
    aurc, e_aurc, pts = _aurc_continuous(ac, af)
    summary["cal_all"] = {
        "n": int(len(ac)), "auroc": round(_auroc(ac, af), 4),
        "ece_raw": round(_ece(ac, af), 4), "ece_temp_scaled": round(_ece(ac, acal), 4),
        "aurc_pct": round(aurc * 100, 2), "e_aurc_pct": round(e_aurc * 100, 2), "cov_80": pts["cov_80"],
    }
    if zs_corr:
        zc, zf = np.concatenate(zs_corr), np.concatenate(zs_conf)
        zaurc, _, zpts = _aurc_continuous(zc, zf)
        summary["cal_zeroshot"] = {"n": int(len(zc)), "auroc": round(_auroc(zc, zf), 4), "aurc_pct": round(zaurc * 100, 2), "cov_80": zpts["cov_80"]}

    out_p = os.path.join(a.out_dir, f"{a.model}_summary.json")
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n>>> FINISHED v3 {a.model.upper()} | InDom6={summary['mean_indomain_6']:.2f} | 0Shot3={summary['mean_zeroshot_3']:.2f} | "
          f"All9={summary['mean_all_9']:.2f} | Cal-AUROC={summary['cal_all']['auroc']:.4f} (AURC={summary['cal_all']['aurc_pct']:.2f}%) -> {out_p}\n", flush=True)


if __name__ == "__main__":
    main()
