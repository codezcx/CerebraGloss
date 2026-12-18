"""Unified 8-GPU Data-Parallel vLLM Evaluation Suite for VeriEEG v3 (All 9 Real EEG Benchmarks).

Evaluates any HuggingFace Qwen3.5 checkpoint across:
  In-Domain (6 Supervised Multi-Corpus Benchmarks):
    1. TUSZ   (Seizure bAcc/Sens/Spec + 5-class Type Acc + Channel Loc F1)
    2. HMC    (Pure 4-ch EEG: 5-class AASM bAcc & 4-class excl. REM bAcc)
    3. TUAB   (Routine Clinical Normal vs Abnormal bAcc/Sens/Spec)
    4. TUEV   (6-class Clinical Event & Real Hospital Artifact bAcc + Macro-F1 + Real Artf/Eyem Recall)
    5. EEGMAT (Cognitive Mental Arithmetic vs Rest bAcc/Sens/Spec)
    6. ADFTD  (3-class Clinical Dementia AD / FTD / CN bAcc + Macro-F1)
  Zero-Shot External Hospital Transfer (3 Unseen Cohorts):
    7. CHB-MIT  (Pediatric Epilepsy 18-ch Bipolar Seizure bAcc)
    8. Siena    (Adult Epilepsy 19-ch Seizure bAcc)
    9. SleepEDF (Cross-Hospital 2-ch Pure-EEG 5-class AASM Sleep bAcc)
"""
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

from prompts_v3 import build_prompt_v3
from rewards_v3 import ADFTD_CLASSES, EEGMAT_CLASSES, TUEV_CLASSES, parse_prediction_v3


def _worker_run(rank: int, gpu_id: str, model_path: str, jobs: List[Dict],
                view: str, thinking: bool, use_protocol: bool,
                max_tokens: int, temperature: float, out_queue: mp.Queue):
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

    img_cache = {}
    inputs = []
    for job in jobs:
        img_path = job["dual_png"] if view == "dual" else job["wave_png"]
        if img_path not in img_cache:
            img_cache[img_path] = Image.open(img_path).convert("RGB")
        prompt_text = build_prompt_v3(
            task=job["task"],
            n_ch=int(job["n_ch"]),
            dur_s=float(job.get("dur_s", 10.0)),
            view=view,
            use_protocol=use_protocol,
        )
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
        chat_prompt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        inputs.append({"prompt": chat_prompt, "multi_modal_data": {"image": img_cache[img_path]}})

    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    outputs = llm.generate(inputs, sampling_params=sp, use_tqdm=(rank == 0))
    res = []
    for job, out in zip(jobs, outputs):
        res.append({"id": job["id"], "task": job["task"], "text": out.outputs[0].text})
    out_queue.put((rank, res))


def _binary_metrics(y_true: List[int], y_pred: List[int]) -> Dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    bacc = 0.5 * (sens + spec)
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "n": len(y_true), "acc": round(acc * 100, 2), "bacc": round(bacc * 100, 2),
        "sens": round(sens * 100, 2), "spec": round(spec * 100, 2), "f1": round(f1 * 100, 2),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def _multiclass_metrics(y_true: List[str], y_pred: List[str], classes: List[str]) -> Dict:
    recalls, f1s = {}, {}
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        r = tp / (tp + fn) if (tp + fn) else 0.0
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        recalls[c] = round(r * 100, 2)
        f1s[c] = round((2 * pr * r / (pr + r) if (pr + r) else 0.0) * 100, 2)
    valid_cls = [c for c in classes if any(t == c for t in y_true)]
    bacc = float(np.mean([recalls[c] for c in valid_cls])) if valid_cls else 0.0
    mf1 = float(np.mean([f1s[c] for c in valid_cls])) if valid_cls else 0.0
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true)) * 100.0
    return {
        "n": len(y_true), "acc": round(acc, 2), "bacc": round(bacc, 2),
        "macro_f1": round(mf1, 2), "per_class_recall": recalls,
    }


def score_v3(meta_by_id: Dict[str, Dict], preds: List[Dict]) -> Dict:
    """Compute exact full-denominator metrics across all 9 v3 benchmarks."""
    by_task = defaultdict(list)
    for p in preds:
        gt = meta_by_id[p["id"]]
        parsed = parse_prediction_v3(gt["task"], p["text"])
        by_task[gt["task"]].append({"gt": gt, "parsed": parsed, "text": p["text"]})

    summary = {}

    # 1. Binary Seizure Tasks (TUSZ, CHB-MIT, Siena)
    for task in ("tusz", "chbmit", "siena"):
        rows = by_task.get(task, [])
        if not rows:
            continue
        inv_n = sum(1 for r in rows if not r["parsed"]["valid"])
        y_true = [int(r["gt"]["label"]) for r in rows]
        y_pred = [int(r["parsed"]["pred"]) if r["parsed"]["valid"] else (1 - int(r["gt"]["label"])) for r in rows]
        entry = {
            "n_total": len(rows),
            "invalid_rate": round(inv_n / len(rows) * 100, 2),
            "overall": _binary_metrics(y_true, y_pred),
        }
        if task == "tusz":
            seiz_rows = [r for r in rows if int(r["gt"]["label"]) == 1]
            type_all = [r for r in seiz_rows if r["gt"].get("seizure_type")]
            type_hit = sum(1 for r in type_all if r["parsed"]["valid"] and r["parsed"]["type"] == r["gt"]["seizure_type"])
            type_det = [r for r in type_all if r["parsed"]["valid"] and r["parsed"]["pred"] == 1]
            type_hit_cond = sum(1 for r in type_det if r["parsed"]["type"] == r["gt"]["seizure_type"])

            def _ch_f1(subset):
                ps, rs, f1s = [], [], []
                for r in subset:
                    gt_ch = {c.upper().split("-")[0] for c in r["gt"].get("seizing_electrodes", [])}
                    if not gt_ch:
                        continue
                    pr_ch = r["parsed"]["channels"] if (r["parsed"]["valid"] and r["parsed"]["pred"] == 1) else set()
                    if not pr_ch:
                        ps.append(0.0); rs.append(0.0); f1s.append(0.0)
                    else:
                        tp = len(gt_ch & pr_ch)
                        pv, rv = tp / len(pr_ch), tp / len(gt_ch)
                        ps.append(pv); rs.append(rv)
                        f1s.append(2 * pv * rv / (pv + rv) if (pv + rv) else 0.0)
                return {
                    "n": len(f1s),
                    "prec": round(float(np.mean(ps)) * 100, 2) if ps else 0.0,
                    "rec": round(float(np.mean(rs)) * 100, 2) if rs else 0.0,
                    "f1": round(float(np.mean(f1s)) * 100, 2) if f1s else 0.0,
                }
            entry["type_acc_all"] = round(type_hit / max(1, len(type_all)) * 100, 2)
            entry["type_acc_cond"] = round(type_hit_cond / max(1, len(type_det)) * 100, 2)
            entry["loc_all"] = _ch_f1(seiz_rows)
            entry["loc_cond"] = _ch_f1([r for r in seiz_rows if r["parsed"]["valid"] and r["parsed"]["pred"] == 1])
        summary[task] = entry

    # 2. Sleep Staging Tasks (HMC, SleepEDF 0-shot)
    for task in ("hmc", "sleepedf"):
        rows = by_task.get(task, [])
        if not rows:
            continue
        inv_n = sum(1 for r in rows if not r["parsed"]["valid"])
        m5 = _multiclass_metrics(
            [r["gt"]["label"] for r in rows],
            [r["parsed"]["pred"] if r["parsed"]["valid"] else "WRONG" for r in rows],
            ["W", "N1", "N2", "N3", "REM"],
        )
        rows4 = [r for r in rows if r["gt"]["label"] != "REM"]
        m4 = _multiclass_metrics(
            [r["gt"]["label"] for r in rows4],
            [r["parsed"]["pred"] if r["parsed"]["valid"] else "WRONG" for r in rows4],
            ["W", "N1", "N2", "N3"],
        )
        summary[task] = {
            "n_total": len(rows),
            "invalid_rate": round(inv_n / len(rows) * 100, 2),
            "five_class_overall": m5,
            "four_class_overall": m4,
        }

    # 3. Binary Clinical/Cognitive Tasks (TUAB, EEGMAT)
    for task, pos_lbl in (("tuab", "abnormal"), ("eegmat", "arithmetic")):
        rows = by_task.get(task, [])
        if not rows:
            continue
        inv_n = sum(1 for r in rows if not r["parsed"]["valid"])
        y_true = [1 if r["gt"]["label"] == pos_lbl else 0 for r in rows]
        y_pred = [
            (1 if r["parsed"]["pred"] == pos_lbl else 0) if r["parsed"]["valid"] else (1 - yt)
            for r, yt in zip(rows, y_true)
        ]
        summary[task] = {
            "n_total": len(rows),
            "invalid_rate": round(inv_n / len(rows) * 100, 2),
            "overall": _binary_metrics(y_true, y_pred),
        }

    # 4. Multi-class Clinical Tasks (TUEV 6-class, ADFTD 3-class)
    for task, cls_list in (("tuev", TUEV_CLASSES), ("adftd", ADFTD_CLASSES)):
        rows = by_task.get(task, [])
        if not rows:
            continue
        inv_n = sum(1 for r in rows if not r["parsed"]["valid"])
        mc = _multiclass_metrics(
            [r["gt"]["label"] for r in rows],
            [r["parsed"]["pred"] if r["parsed"]["valid"] else "WRONG" for r in rows],
            cls_list,
        )
        summary[task] = {
            "n_total": len(rows),
            "invalid_rate": round(inv_n / len(rows) * 100, 2),
            "overall": mc,
        }

    # 5. Aggregate Unweighted Means (Mean-InDomain-6, Mean-ZeroShot-3, Mean-All-9)
    def _bacc(t: str):
        if t not in summary:
            return None
        if t in ("hmc", "sleepedf"):
            return summary[t]["five_class_overall"]["bacc"]
        return summary[t]["overall"]["bacc"]

    in_dom = [v for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd") if (v := _bacc(t)) is not None]
    zero_sh = [v for t in ("chbmit", "siena", "sleepedf") if (v := _bacc(t)) is not None]
    legacy4 = [v for t in ("tusz", "hmc", "tuab", "chbmit") if (v := _bacc(t)) is not None]
    all9 = in_dom + zero_sh
    summary["aggregates"] = {
        "mean_indomain_6": round(float(np.mean(in_dom)), 2) if in_dom else 0.0,
        "mean_zeroshot_3": round(float(np.mean(zero_sh)), 2) if zero_sh else 0.0,
        "mean_all_9": round(float(np.mean(all9)), 2) if all9 else 0.0,
        "mean_legacy_4": round(float(np.mean(legacy4)), 2) if legacy4 else 0.0,
        "n_indomain_tasks": len(in_dom),
        "n_zeroshot_tasks": len(zero_sh),
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v3", "test_meta.jsonl"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--view", choices=["dual", "wave"], default="dual")
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--use-protocol", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    meta = [json.loads(line) for line in open(a.meta)]
    if a.limit > 0:
        meta = meta[: a.limit]
    meta_by_id = {m["id"]: m for m in meta}
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]

    t0 = time.time()
    print(f"[eval_suite_v3] model={a.model} view={a.view} thinking={bool(a.thinking)} "
          f"n={len(meta)} gpus={gpus}", flush=True)

    n_gpu = min(len(gpus), max(1, len(meta)))
    shards = [meta[i::n_gpu] for i in range(n_gpu)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    for rank in range(n_gpu):
        p = ctx.Process(
            target=_worker_run,
            args=(rank, gpus[rank], a.model, shards[rank], a.view, bool(a.thinking),
                  bool(a.use_protocol), a.max_tokens, a.temperature, q),
        )
        p.start()
        procs.append(p)

    all_preds = []
    for _ in range(n_gpu):
        _, res = q.get()
        all_preds.extend(res)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    elapsed = time.time() - t0
    pred_path = os.path.join(a.out_dir, "predictions.jsonl")
    with open(pred_path, "w") as f:
        for p in all_preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = score_v3(meta_by_id, all_preds)
    report = {
        "model": a.model,
        "view": a.view,
        "thinking": bool(a.thinking),
        "elapsed_s": round(elapsed, 1),
        "summary": summary,
    }
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n===== VERIEEG v3 SUMMARY ({a.out_dir}, {elapsed:.1f}s, {len(all_preds)/max(elapsed,1e-3):.1f} req/s) =====", flush=True)
    for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd", "chbmit", "siena", "sleepedf"):
        if t not in summary:
            continue
        d = summary[t]
        tag = "[0-SHOT]" if t in ("chbmit", "siena", "sleepedf") else "[IN-DOM]"
        if t == "tusz":
            o = d["overall"]
            print(f"  {t:8s} {tag}: bAcc={o['bacc']:5.2f} (Sens={o['sens']:5.2f}, Spec={o['spec']:5.2f}) | TypeC={d['type_acc_cond']:5.2f} | LocF1={d['loc_cond']['f1']:5.2f} | inv={d['invalid_rate']:.1f}%")
        elif t in ("hmc", "sleepedf"):
            m5 = d["five_class_overall"]
            print(f"  {t:8s} {tag}: 5cls bAcc={m5['bacc']:5.2f} (mF1={m5['macro_f1']:5.2f}) | recalls={m5['per_class_recall']} | inv={d['invalid_rate']:.1f}%")
        elif t in ("tuev", "adftd"):
            o = d["overall"]
            print(f"  {t:8s} {tag}: bAcc={o['bacc']:5.2f} (mF1={o['macro_f1']:5.2f}) | recalls={o['per_class_recall']} | inv={d['invalid_rate']:.1f}%")
        else:
            o = d["overall"]
            print(f"  {t:8s} {tag}: bAcc={o['bacc']:5.2f} (Sens={o['sens']:5.2f}, Spec={o['spec']:5.2f}) | inv={d['invalid_rate']:.1f}%")
    ag = summary["aggregates"]
    print(f"  --> Mean-InDom({ag['n_indomain_tasks']})={ag['mean_indomain_6']:.2f} | Mean-0Shot({ag['n_zeroshot_tasks']})={ag['mean_zeroshot_3']:.2f} | "
          f"Mean-All({ag['n_indomain_tasks']+ag['n_zeroshot_tasks']})={ag['mean_all_9']:.2f} | Legacy-Mean4={ag['mean_legacy_4']:.2f}", flush=True)


if __name__ == "__main__":
    main()
