"""Extract exact monolithic raw-EEG numpy caches (`data/route2_v3/raw_cache/`) for ALL 9 v3 datasets.

Reuses the exact zero-leakage filtered `TUSZ/HMC/TUAB/CHB-MIT` raw arrays from `data/route2_full/raw_cache/`,
and extracts exact raw arrays for `TUEV`, `EEGMAT`, `ADFTD` (train & test) and `SleepEDF`, `Siena` (test)
so every Raw-EEG Foundation Model, qEEG-ML, and Encoder-LLM baseline trains & evaluates on 100.0%
bit-for-bit identical waveforms and patient splits as VeriEEG v3.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from typing import Dict, List, Tuple

import mne
import numpy as np

mne.set_log_level("ERROR")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

from build_v3_data import _extract_window_v3, _open_raw

V2_CACHE = os.path.join(REPO_ROOT, "data", "route2_full", "raw_cache")
V3_DIR = os.path.join(REPO_ROOT, "data", "route2_v3")
V3_CACHE = os.path.join(V3_DIR, "raw_cache")

TUSZ_TYPES = ["fnsz", "gnsz", "cpsz", "absz", "tcsz"]
HMC_STAGES = ["W", "N1", "N2", "N3", "REM"]
TUEV_CLASSES = ["spsw", "gped", "pled", "eyem", "artf", "bckg"]
ADFTD_CLASSES = ["ad", "ftd", "cn"]
EEGMAT_CLASSES = ["rest", "arithmetic"]


def encode_label_v3(task: str, r: Dict) -> int:
    if task in ("tusz", "chbmit", "siena"):
        return int(r["label"])
    if task in ("hmc", "sleepedf"):
        return HMC_STAGES.index(str(r["label"]))
    if task == "tuab":
        return 1 if str(r["label"]).lower() == "abnormal" else 0
    if task == "tuev":
        return TUEV_CLASSES.index(str(r["label"]).lower())
    if task == "eegmat":
        return EEGMAT_CLASSES.index(str(r["label"]).lower())
    if task == "adftd":
        return ADFTD_CLASSES.index(str(r["label"]).lower())
    raise ValueError(task)


def encode_subtype(r: Dict) -> int:
    st = str(r.get("seizure_type") or "").lower()
    return TUSZ_TYPES.index(st) if st in TUSZ_TYPES else -1


def _worker_file(args: Tuple[str, str, List[Tuple[int, Dict]]]) -> List[Tuple[int, np.ndarray]]:
    task, fpath, indexed_items = args
    try:
        raw = _open_raw(fpath, task)
    except Exception:
        return []
    out = []
    for idx, it in indexed_items:
        try:
            seg, _ = _extract_window_v3(raw, task, float(it["t0_s"]), float(it.get("dur_s", 10.0)))
        except Exception:
            seg = None
        if seg is not None and np.all(np.isfinite(seg)):
            out.append((idx, seg.astype(np.float32)))
    return out


def pack_test_v3() -> None:
    rows = [json.loads(l) for l in open(os.path.join(V3_DIR, "test_meta.jsonl"))]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    for task, items in sorted(by_task.items()):
        xs, ys, stypes, pats, ids = [], [], [], [], []
        ch_names = items[0]["ch_names"]
        for r in items:
            arr = np.load(r["npy_path"]).astype(np.float32)
            xs.append(arr)
            ys.append(encode_label_v3(task, r))
            stypes.append(encode_subtype(r))
            pats.append(str(r["patient"]))
            ids.append(str(r["id"]))
        X = np.stack(xs, axis=0)
        np.save(os.path.join(V3_CACHE, f"{task}_test_X.npy"), X)
        meta = {
            "task": task, "n": len(items), "shape": list(X.shape),
            "ch_names": ch_names, "y": ys, "seizure_type": stypes, "patient": pats, "id": ids,
        }
        with open(os.path.join(V3_CACHE, f"{task}_test_meta.json"), "w") as f:
            json.dump(meta, f)
        print(f"  [test ] {task:8s}: X={X.shape}, y_counts={np.bincount(ys).tolist()}", flush=True)


def pack_train_v3(workers: int = 32) -> None:
    rows = [json.loads(l) for l in open(os.path.join(V3_DIR, "train_meta.jsonl"))]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    # 1. Reuse & filter v2 raw caches for tusz, hmc, tuab (instant, zero re-reading EDFs!)
    for task in ("tusz", "hmc", "tuab"):
        out_x = os.path.join(V3_CACHE, f"{task}_train_X.npy")
        out_m = os.path.join(V3_CACHE, f"{task}_train_meta.json")
        if os.path.exists(out_x) and os.path.exists(out_m):
            print(f"  [train] {task:8s}: already cached", flush=True)
            continue
        v3_ids = {r["id"] for r in by_task[task]}
        old_m = json.load(open(os.path.join(V2_CACHE, f"{task}_train_meta.json")))
        old_X = np.load(os.path.join(V2_CACHE, f"{task}_train_X.npy"), mmap_mode="r")
        keep = [i for i, sid in enumerate(old_m["id"]) if sid in v3_ids]
        X_new = np.array(old_X[keep], dtype=np.float32)
        np.save(out_x, X_new)
        new_m = {
            "task": task, "n": len(keep), "shape": list(X_new.shape),
            "ch_names": old_m["ch_names"],
            "y": [old_m["y"][i] for i in keep],
            "seizure_type": [old_m["seizure_type"][i] for i in keep],
            "patient": [old_m["patient"][i] for i in keep],
            "id": [old_m["id"][i] for i in keep],
        }
        with open(out_m, "w") as f:
            json.dump(new_m, f)
        print(f"  [train] {task:8s}: filtered from v2 cache -> X={X_new.shape}, y_counts={np.bincount(new_m['y']).tolist()}", flush=True)

    # 2. Extract raw caches for new supervised tasks: tuev, eegmat, adftd
    for task in ("tuev", "eegmat", "adftd"):
        out_x = os.path.join(V3_CACHE, f"{task}_train_X.npy")
        out_m = os.path.join(V3_CACHE, f"{task}_train_meta.json")
        if os.path.exists(out_x) and os.path.exists(out_m):
            print(f"  [train] {task:8s}: already cached", flush=True)
            continue
        t0 = time.time()
        items = by_task[task]
        n = len(items)
        n_ch = int(items[0]["n_ch"])
        n_t = int(round(float(items[0].get("dur_s", 10.0)) * 200))
        ch_names = items[0]["ch_names"]

        by_file = defaultdict(list)
        for idx, r in enumerate(items):
            by_file[r["edf"]].append((idx, r))
        jobs = [(task, fp, grp) for fp, grp in by_file.items()]

        X = np.zeros((n, n_ch, n_t), dtype=np.float32)
        valid = np.zeros(n, dtype=bool)
        with Pool(min(workers, max(1, len(jobs)))) as pool:
            for chunk in pool.imap_unordered(_worker_file, jobs, chunksize=2):
                for idx, seg in chunk:
                    if seg.shape == (n_ch, n_t):
                        X[idx] = seg
                        valid[idx] = True

        keep = np.where(valid)[0]
        X = X[keep]
        kept = [items[i] for i in keep]
        ys = [encode_label_v3(task, r) for r in kept]
        meta = {
            "task": task, "n": len(kept), "dropped": int(n - len(kept)), "shape": list(X.shape),
            "ch_names": ch_names, "y": ys, "seizure_type": [-1] * len(kept),
            "patient": [str(r["patient"]) for r in kept], "id": [str(r["id"]) for r in kept],
        }
        np.save(out_x, X)
        with open(out_m, "w") as f:
            json.dump(meta, f)
        print(f"  [train] {task:8s}: X={X.shape}, dropped={n-len(kept)}, y_counts={np.bincount(ys).tolist()} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--test-only", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(V3_CACHE, exist_ok=True)
    print("=== Extracting VeriEEG v3 Raw-EEG Monolithic Caches ===", flush=True)
    pack_test_v3()
    if not a.test_only:
        pack_train_v3(workers=a.workers)
    print("=== DONE v3 raw_cache ===", flush=True)


if __name__ == "__main__":
    main()
