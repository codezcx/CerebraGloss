"""Fast Parallel Renderer for VeriEEG v4 (54,444 train + 2,904 test windows -> data/route2_v4/).

Reads 100.0% bit-for-bit identical raw EEG arrays from `data/route2_v3/raw_cache/` (guaranteeing ZERO patient leakage
and exact parity with all 14 external baselines), renders every window with `render_dual_view_v4` (1344 x 864 px),
and writes `data/route2_v4/train_meta.jsonl` & `data/route2_v4/test_meta.jsonl` with updated `dual_png` & v4 DSP fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v4"))

from dual_view_v4 import extract_dsp_features_v4, format_dsp_caption_v4, render_dual_view_v4

V3_DIR = os.path.join(REPO_ROOT, "data", "route2_v3")
V3_CACHE = os.path.join(V3_DIR, "raw_cache")
V4_DIR = os.path.join(REPO_ROOT, "data", "route2_v4")
V4_IMG = os.path.join(V4_DIR, "dual_view")


def _shard(item_id: str) -> str:
    return f"{int(hashlib.md5(item_id.encode('utf-8')).hexdigest()[:4], 16) % 100:02d}"


# Global per-worker mmap handles to avoid reloading big arrays
_MMAP_CACHE: Dict[str, np.ndarray] = {}


def _get_mmap(npy_path: str) -> np.ndarray:
    arr = _MMAP_CACHE.get(npy_path)
    if arr is None:
        arr = np.load(npy_path, mmap_mode="r")
        _MMAP_CACHE[npy_path] = arr
    return arr


def _render_chunk(args: Tuple[str, str, List[Tuple[int, Dict]]]) -> List[Dict]:
    npy_path, out_root, items = args
    arr = _get_mmap(npy_path)
    out = []
    for arr_idx, row in items:
        seg = np.array(arr[arr_idx], dtype=np.float64)
        ch_names = row["ch_names"]
        scale_uv = float(row.get("scale_uv", 100.0))
        out_png = os.path.join(out_root, _shard(row["id"]), f"{row['id']}.png")
        feats = extract_dsp_features_v4(seg, ch_names, fs=200.0)
        if not os.path.exists(out_png):
            clean_feats = render_dual_view_v4(seg, ch_names, out_png, fs=200.0, scale_uv=scale_uv, feats=feats)
        else:
            clean_feats = {k: v for k, v in feats.items() if not k.startswith("_") and k != "band_matrix"}
        new_row = dict(row)
        new_row["dual_png"] = out_png
        new_row["paf_hz"] = clean_feats["paf_hz"]
        new_row["front_theta"] = clean_feats["front_theta"]
        new_row["post_alpha"] = clean_feats["post_alpha"]
        new_row["dar_front"] = clean_feats["dar_front"]
        new_row["dar_post"] = clean_feats["dar_post"]
        new_row["sigma_rel"] = clean_feats["sigma_rel"]
        new_row["med_std_uv"] = clean_feats["med_std_uv"]
        new_row["mean_sync"] = clean_feats["mean_sync"]
        new_row["evolution_ratio"] = clean_feats["evolution_ratio"]
        new_row["dsp_caption"] = format_dsp_caption_v4(clean_feats, ch_names)
        out.append(new_row)
    return out


def render_split(split: str, workers: int) -> None:
    src_meta = os.path.join(V3_DIR, f"{split}_meta.jsonl")
    dst_meta = os.path.join(V4_DIR, f"{split}_meta.jsonl")
    rows = [json.loads(l) for l in open(src_meta)]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    jobs = []
    for task, items in sorted(by_task.items()):
        c_meta = json.load(open(os.path.join(V3_CACHE, f"{task}_{split}_meta.json")))
        id_to_idx = {sid: i for i, sid in enumerate(c_meta["id"])}
        npy_path = os.path.join(V3_CACHE, f"{task}_{split}_X.npy")
        indexed = []
        missing = 0
        for r in items:
            idx = id_to_idx.get(r["id"])
            if idx is None:
                missing += 1
                continue
            indexed.append((idx, r))
        assert missing == 0, f"{task} {split} missing {missing} items in raw_cache!"
        chunk_sz = 32
        for s in range(0, len(indexed), chunk_sz):
            jobs.append((npy_path, V4_IMG, indexed[s : s + chunk_sz]))

    t0 = time.time()
    print(f"[render_v4:{split}] Rendering {len(rows)} crisp 1344x864 panels across {workers} workers ({len(jobs)} chunks)...", flush=True)
    rendered = []
    done_cnt = 0
    with Pool(workers) as pool:
        for chunk_out in pool.imap_unordered(_render_chunk, jobs, chunksize=1):
            rendered.extend(chunk_out)
            done_cnt += len(chunk_out)
            if done_cnt % 5000 < 32 or done_cnt == len(rows):
                el = time.time() - t0
                rate = done_cnt / max(el, 1e-6)
                rem = (len(rows) - done_cnt) / max(rate, 1e-6)
                print(f"  [{split}] {done_cnt}/{len(rows)} ({100*done_cnt/len(rows):.1f}%) | {rate:.1f} img/s | ETA {rem/60:.1f}m", flush=True)

    # Restore deterministic original order
    by_id = {r["id"]: r for r in rendered}
    ordered = [by_id[r["id"]] for r in rows]
    os.makedirs(V4_DIR, exist_ok=True)
    with open(dst_meta, "w") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[render_v4:{split}] Saved {len(ordered)} rows -> {dst_meta} in {(time.time()-t0)/60:.2f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(V4_IMG, exist_ok=True)
    for h in range(100):
        os.makedirs(os.path.join(V4_IMG, f"{h:02d}"), exist_ok=True)
    render_split("test", workers=min(a.workers, 64))
    render_split("train", workers=a.workers)


if __name__ == "__main__":
    main()
