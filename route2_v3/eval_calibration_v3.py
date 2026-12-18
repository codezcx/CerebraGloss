"""Single-Pass Decision-Token Confidence & Calibration Suite for VeriEEG v3 (All 9 Benchmarks).

Extracts exact single-pass normalized decision-token probability p(y_hat | x, [think]) from vLLM
top-k logprobs during greedy decoding, saves per-item confidence JSONL (enabling neurophysiological
grey-zone N1 / confidence-gated Direct->Reasoning cascade analyses!), and computes per-dataset &
pooled AUROC, ECE (raw & 5-fold CV temp-scaled), Brier, AURC, E-AURC, and selective accuracy curve.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

from prompts_v3 import build_prompt_v3
from rewards_v3 import parse_prediction_v3


def _extract_conf_v3(task: str, token_texts: List[str], token_logprobs: List[Dict]) -> Tuple[float, float]:
    joined = "".join(token_texts)
    ans_start = joined.lower().find("<answer>")
    if ans_start < 0:
        return 0.5, 0.0

    ans_toks = []
    pos = 0
    for s, lp in zip(token_texts, token_logprobs):
        s0, s1 = pos, pos + len(s)
        pos = s1
        if s1 > ans_start + 8 and lp:
            ans_toks.append((s, lp))
            if "</answer>" in s.lower():
                break

    after_colon = []
    found_c = False
    for s, lp in ans_toks:
        if not found_c:
            if ":" in s:
                found_c = True
                tail = s.split(":", 1)[1].strip()
                if tail:
                    after_colon.append((tail, lp))
            continue
        if s.strip() in (";", "</", "<", "</answer>"):
            break
        if ";" in s or "<" in s:
            part = re.split(r"[;<]", s)[0].strip()
            if part:
                after_colon.append((part, lp))
            break
        if s.strip():
            after_colon.append((s.strip(), lp))
            if len(after_colon) >= 3:
                break

    if not after_colon:
        return 0.5, 0.0

    logp_sum = 0.0
    min_margin = 10.0
    for _, lp in after_colon:
        vals = sorted(lp.values(), reverse=True)
        top1 = vals[0]
        top2 = vals[1] if len(vals) > 1 else (top1 - 10.0)
        logp_sum += top1
        min_margin = min(min_margin, top1 - top2)

    tok0, lp0 = after_colon[0]
    t0 = tok0.lower()
    lps0: Dict[str, float] = {}
    for k, v in lp0.items():
        kn = k.strip().lower()
        if kn not in lps0 or v > lps0[kn]:
            lps0[kn] = v

    # Exact binary softmax normalization over competing class tokens
    if task in ("tusz", "chbmit", "siena") and t0 in ("yes", "no"):
        if "yes" in lps0 and "no" in lps0:
            m = max(lps0["yes"], lps0["no"])
            py, pn = math.exp(lps0["yes"] - m), math.exp(lps0["no"] - m)
            return float(max(py, pn) / (py + pn)), float(abs(lps0["yes"] - lps0["no"]))
    if task == "tuab" and (t0.startswith("norm") or t0.startswith("abnorm")):
        pn = max([v for k, v in lps0.items() if k.startswith("norm")], default=None)
        pa = max([v for k, v in lps0.items() if k.startswith("abnorm")], default=None)
        if pn is not None and pa is not None:
            m = max(pn, pa)
            en, ea = math.exp(pn - m), math.exp(pa - m)
            return float(max(en, ea) / (en + ea)), float(abs(pn - pa))
    if task == "eegmat" and (t0.startswith("rest") or t0.startswith("arith")):
        pr = max([v for k, v in lps0.items() if k.startswith("rest")], default=None)
        pa = max([v for k, v in lps0.items() if k.startswith("arith")], default=None)
        if pr is not None and pa is not None:
            m = max(pr, pa)
            er, ea = math.exp(pr - m), math.exp(pa - m)
            return float(max(er, ea) / (er + ea)), float(abs(pr - pa))

    prob = float(max(0.01, min(0.9999, math.exp(logp_sum))))
    return prob, float(max(0.0, min_margin))


def _worker_run(rank: int, gpu_id: str, model_path: str, rows: List[Dict],
                view: str, thinking: bool, max_tokens: int, out_queue: mp.Queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.82,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()

    inputs = []
    for r in rows:
        img = Image.open(r["wave_png"] if view == "wave" else r["dual_png"]).convert("RGB")
        p = build_prompt_v3(r["task"], int(r["n_ch"]), float(r.get("dur_s", 10.0)), view=view, use_protocol=True)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
        cp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        inputs.append({"prompt": cp, "multi_modal_data": {"image": img}})

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=8)
    outputs = llm.generate(inputs, sampling_params=sp, use_tqdm=(rank == 0))

    res = []
    for r, out in zip(rows, outputs):
        o = out.outputs[0]
        tok_texts = [tok.decode([tid]) for tid in o.token_ids]
        lp_list = [
            ({tok.decode([k]): float(v.logprob) for k, v in step_lp.items()} if step_lp else {})
            for step_lp in (o.logprobs or [])
        ]
        prob, margin = _extract_conf_v3(r["task"], tok_texts, lp_list)
        res.append({"id": r["id"], "task": r["task"], "label": r["label"], "text": o.text, "prob": prob, "margin": margin})
    out_queue.put((rank, res))


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(s, dtype=np.float64)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    u = float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p > b0) & (p <= b1) if b0 > 0 else (p >= b0) & (p <= b1)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def _temp_scale_cv(y: np.ndarray, p: np.ndarray, n_folds: int = 5) -> np.ndarray:
    p_clip = np.clip(p, 1e-4, 1.0 - 1e-4)
    logits = np.log(p_clip / (1.0 - p_clip))
    cal = np.zeros_like(p_clip)
    idx = np.arange(len(y))
    for k in range(n_folds):
        val = (idx % n_folds == k)
        tr = ~val
        def nll(T):
            z = logits[tr] / max(T, 0.05)
            q = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
            return -float(np.mean(y[tr] * np.log(q + 1e-9) + (1 - y[tr]) * np.log(1 - q + 1e-9)))
        res = minimize_scalar(nll, bounds=(0.2, 10.0), method="bounded")
        cal[val] = 1.0 / (1.0 + np.exp(-np.clip(logits[val] / float(res.x), -20, 20)))
    return cal


def _aurc_continuous(y: np.ndarray, s: np.ndarray) -> Tuple[float, float, Dict]:
    order = np.argsort(s)[::-1]
    ys = y[order]
    n = len(ys)
    ks = np.arange(1, n + 1)
    aurc = float(np.mean(np.cumsum(1.0 - ys) / ks))
    acc = float(np.mean(y))
    ora_ys = np.concatenate([np.ones(int(round(acc * n))), np.zeros(n - int(round(acc * n)))])
    ora_aurc = float(np.mean(np.cumsum(1.0 - ora_ys) / ks))
    pts = {f"cov_{int(cov*100)}": round(float(np.mean(ys[:max(1, int(round(cov * n)))])) * 100, 2)
           for cov in (1.00, 0.90, 0.80, 0.70, 0.60)}
    return aurc, aurc - ora_aurc, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v3", "test_meta.jsonl"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-preds", default="")
    ap.add_argument("--view", default="dual", choices=["dual", "wave"])
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=256)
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
    procs = [ctx.Process(target=_worker_run, args=(r, gpus[r], a.model, shards[r], a.view, bool(a.thinking), a.max_tokens, q))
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
    print(f"\n===== VERIEEG v3 CALIBRATION ({a.model}, think={bool(a.thinking)}) =====", flush=True)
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
