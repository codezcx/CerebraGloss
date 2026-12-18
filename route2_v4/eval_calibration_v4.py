"""Single-Pass Decision-Token Confidence & Calibration Suite for VeriEEG v4 (All 9 Benchmarks)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v4"))

from eval_calibration_v3 import _aurc_continuous, _auroc, _ece, _extract_conf_v3, _temp_scale_cv
from prompts_v4 import build_prompt_v4
from rewards_v3 import parse_prediction_v3


def _worker_run(rank: int, gpu_id: str, model_path: str, jobs: List[Dict],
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
        img = Image.open(j["dual_png"]).convert("RGB")
        p_txt = build_prompt_v4(j["task"], int(j["n_ch"]), float(j.get("dur_s", 10.0)), use_protocol=True)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p_txt}]}]
        cp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        inputs.append({"prompt": cp, "multi_modal_data": {"image": img}})

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=10)
    outputs = llm.generate(inputs, sampling_params=sp, use_tqdm=(rank == 0))
    res = []
    for j, out in zip(jobs, outputs):
        o0 = out.outputs[0]
        t_texts, t_lps = [], []
        for tid, lp_dict in zip(o0.token_ids, o0.logprobs or []):
            t_texts.append(tok.decode([tid]))
            d = {}
            if lp_dict:
                for k_id, obj in lp_dict.items():
                    s_k = obj.decoded_token if getattr(obj, "decoded_token", None) is not None else tok.decode([k_id])
                    d[s_k] = float(obj.logprob)
            t_lps.append(d)
        prob, margin = _extract_conf_v3(j["task"], t_texts, t_lps)
        res.append({"id": j["id"], "task": j["task"], "text": o0.text, "prob": prob, "margin": margin})
    out_queue.put((rank, res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v4", "test_meta.jsonl"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-preds", default="")
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.meta)]
    meta_by_id = {r["id"]: r for r in rows}
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    n_gpu = min(len(gpus), max(1, len(rows)))
    shards = [rows[i::n_gpu] for i in range(n_gpu)]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_run, args=(r, gpus[r], a.model, shards[r], bool(a.thinking), a.max_tokens, q))
             for r in range(n_gpu)]
    for p in procs:
        p.start()
    preds = []
    for _ in range(n_gpu):
        _, res = q.get()
        preds.extend(res)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed: {p.exitcode}")

    if a.out_preds:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_preds)), exist_ok=True)
        with open(a.out_preds, "w") as f:
            for p in preds:
                gt = meta_by_id[p["id"]]
                parsed = parse_prediction_v3(gt["task"], p["text"])
                p["pred"] = parsed["pred"]
                p["correct"] = int(parsed["valid"] and parsed["pred"] == gt["label"])
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    by_task = defaultdict(list)
    for p in preds:
        gt = meta_by_id[p["id"]]
        parsed = parse_prediction_v3(gt["task"], p["text"])
        corr = 1 if (parsed["valid"] and parsed["pred"] == gt["label"]) else 0
        by_task[gt["task"]].append((corr, p["prob"], p["margin"]))
        by_task["ALL"].append((corr, p["prob"], p["margin"]))
        if gt["task"] in ("chbmit", "siena", "sleepedf"):
            by_task["ZEROSHOT"].append((corr, p["prob"], p["margin"]))
        else:
            by_task["INDOMAIN"].append((corr, p["prob"], p["margin"]))

    report = {"model": a.model, "thinking": bool(a.thinking), "elapsed_s": round(time.time() - t0, 1), "metrics": {}}
    print(f"\n===== VERIEEG v4 CALIBRATION ({a.model}, think={bool(a.thinking)}) =====", flush=True)
    for task in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd", "chbmit", "siena", "sleepedf", "INDOMAIN", "ZEROSHOT", "ALL"):
        arr = by_task.get(task, [])
        if not arr:
            continue
        y = np.array([x[0] for x in arr], dtype=np.float64)
        prob = np.array([x[1] for x in arr], dtype=np.float64)
        cal = _temp_scale_cv(y, prob, n_folds=5)
        auroc = _auroc(y, prob)
        ece_raw, ece_cal = _ece(y, prob), _ece(y, cal)
        brier_cal = float(np.mean((cal - y) ** 2))
        aurc, e_aurc, cov_pts = _aurc_continuous(y, prob)
        report["metrics"][task] = {
            "n": len(arr), "acc": round(float(np.mean(y)) * 100, 2),
            "auroc": round(auroc, 4), "ece_raw": round(ece_raw, 4),
            "ece_temp_scaled": round(ece_cal, 4), "brier_cal": round(brier_cal, 4),
            "aurc_pct": round(aurc * 100, 2), "e_aurc_pct": round(e_aurc * 100, 2),
            "selective_acc_by_cov": cov_pts,
        }
        print(f"  {task:9s} (n={len(arr):4d}): Acc={np.mean(y)*100:5.2f}% | AUROC={auroc:.4f} | "
              f"ECE={ece_raw:.4f}->{ece_cal:.4f} | AURC={aurc*100:5.2f}% | "
              f"Sel@80={cov_pts['cov_80']:5.2f}% @60={cov_pts['cov_60']:5.2f}%", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
