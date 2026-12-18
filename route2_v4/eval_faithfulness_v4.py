"""Causal Counterfactual Faithfulness Audit for VeriEEG v4 (Spatial TUSZ + Spectral HMC + Spectral ADFTD)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v4"))

from dual_view import apply_counterfactual_mask
from dual_view_v4 import render_dual_view_v4
from prompts_v4 import build_prompt_v4
from rewards_v3 import mentioned_electrodes, parse_prediction_v3

HMC_DEFINING_BAND = {
    "W": ("alpha", (8.0, 13.0)),
    "N1": ("theta", (4.0, 8.0)),
    "N2": ("sigma", (11.0, 16.0)),
    "N3": ("delta", (0.5, 4.0)),
    "REM": ("theta", (4.0, 8.0)),
}
ADFTD_DEFINING_BAND = {
    "ad": ("theta_delta", (1.0, 8.0)),
    "ftd": ("theta_delta", (1.0, 8.0)),
    "cn": ("alpha", (8.0, 13.0)),
}
CONTROL_BAND = ("hi_beta", (22.0, 30.0))


def _worker_infer(rank: int, gpu_id: str, model_path: str, jobs: List[Dict],
                  thinking: bool, max_tokens: int, out_queue: mp.Queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.80,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    inputs = []
    for j in jobs:
        img = Image.open(j["png"]).convert("RGB")
        p_txt = build_prompt_v4(j["task"], int(j["n_ch"]), float(j.get("dur_s", 10.0)), use_protocol=True)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p_txt}]}]
        cp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        inputs.append({"prompt": cp, "multi_modal_data": {"image": img}})

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outputs = llm.generate(inputs, sampling_params=sp, use_tqdm=(rank == 0))
    res = [{"job": j, "text": o.outputs[0].text} for j, o in zip(jobs, outputs)]
    out_queue.put((rank, res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--preds-jsonl", required=True)
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v4", "test_meta.jsonl"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    cf_img_dir = os.path.join(a.out_dir, "cf_images")
    os.makedirs(cf_img_dir, exist_ok=True)

    meta_by_id = {m["id"]: m for m in (json.loads(l) for l in open(a.meta))}
    base_preds = {d["id"]: d["text"] for d in (json.loads(l) for l in open(a.preds_jsonl))}
    rng = random.Random(a.seed)
    jobs = []

    for iid, txt in base_preds.items():
        gt = meta_by_id.get(iid)
        if not gt or gt["task"] != "tusz" or int(gt["label"]) != 1:
            continue
        parsed = parse_prediction_v3("tusz", txt)
        if not (parsed["valid"] and parsed["pred"] == 1):
            continue
        ch_set = {c.upper() for c in gt["ch_names"]}
        cited = (mentioned_electrodes(parsed["think"]) | parsed["channels"]) & ch_set
        uncited = sorted(ch_set - cited)
        if not cited or not uncited:
            continue
        k = min(len(cited), len(uncited), 8)
        cited_sel = sorted(cited)[:k]
        ctrl_sel = rng.sample(uncited, k)
        raw = np.load(gt["npy_path"])
        for cond, mchs in (("cited", cited_sel), ("random_ctrl", ctrl_sel)):
            cf_raw = apply_counterfactual_mask(raw, gt["ch_names"], fs=200.0, mask_channels=mchs, seed=a.seed)
            png = os.path.join(cf_img_dir, f"{gt['id']}_sp_{cond}.png")
            render_dual_view_v4(cf_raw, gt["ch_names"], png, fs=200.0, scale_uv=float(gt.get("scale_uv", 100.0)))
            jobs.append({"id": gt["id"], "task": "tusz", "n_ch": gt["n_ch"], "dur_s": gt["dur_s"],
                         "gt_label": 1, "audit": "spatial_tusz", "cond": cond, "png": png})

    for task_name, band_map in (("hmc", HMC_DEFINING_BAND), ("adftd", ADFTD_DEFINING_BAND)):
        for iid, txt in base_preds.items():
            gt = meta_by_id.get(iid)
            if not gt or gt["task"] != task_name:
                continue
            parsed = parse_prediction_v3(task_name, txt)
            if not (parsed["valid"] and parsed["pred"] == gt["label"]):
                continue
            raw = np.load(gt["npy_path"])
            _, brng = band_map[str(gt["label"])]
            for cond, rng_hz in (("defining_band", brng), ("control_band", CONTROL_BAND[1])):
                cf_raw = apply_counterfactual_mask(raw, gt["ch_names"], fs=200.0, notch_band=rng_hz, seed=a.seed)
                png = os.path.join(cf_img_dir, f"{gt['id']}_fq_{cond}.png")
                render_dual_view_v4(cf_raw, gt["ch_names"], png, fs=200.0, scale_uv=float(gt.get("scale_uv", 100.0)))
                jobs.append({"id": gt["id"], "task": task_name, "n_ch": gt["n_ch"], "dur_s": gt["dur_s"],
                             "gt_label": gt["label"], "audit": f"spectral_{task_name}", "cond": cond, "png": png})

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    n_gpu = min(len(gpus), max(1, len(jobs)))
    shards = [jobs[i::n_gpu] for i in range(n_gpu)]
    t0 = time.time()
    print(f"[faithfulness_v4] Running {len(jobs)} counterfactual inferences on {n_gpu} GPUs...", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_infer, args=(r, gpus[r], a.model, shards[r], bool(a.thinking), a.max_tokens, q))
             for r in range(n_gpu)]
    for p in procs:
        p.start()
    outs = []
    for _ in range(n_gpu):
        _, res = q.get()
        outs.extend(res)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed: {p.exitcode}")

    stats = defaultdict(lambda: defaultdict(list))
    for item in outs:
        j = item["job"]
        parsed = parse_prediction_v3(j["task"], item["text"])
        flipped = 0 if (parsed["valid"] and parsed["pred"] == j["gt_label"]) else 1
        stats[j["audit"]][j["cond"]].append(flipped)

    summary = {"model": a.model, "elapsed_s": round(time.time() - t0, 1), "audits": {}}
    print(f"\n===== VERIEEG v4 CAUSAL FAITHFULNESS ({a.model}) =====", flush=True)
    for audit, conds in sorted(stats.items()):
        entry = {}
        for c, flips in sorted(conds.items()):
            rate = float(np.mean(flips)) * 100.0 if flips else 0.0
            entry[c] = {"n": len(flips), "flip_rate_pct": round(rate, 2)}
        if "cited" in entry and "random_ctrl" in entry:
            entry["selectivity_ratio"] = round(entry["cited"]["flip_rate_pct"] / max(entry["random_ctrl"]["flip_rate_pct"], 0.1), 2)
        elif "defining_band" in entry and "control_band" in entry:
            entry["selectivity_ratio"] = round(entry["defining_band"]["flip_rate_pct"] / max(entry["control_band"]["flip_rate_pct"], 0.1), 2)
        summary["audits"][audit] = entry
        print(f"  {audit:16s}: {entry}", flush=True)

    with open(os.path.join(a.out_dir, "faithfulness_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
