"""10,000-Resample Stratified Paired Bootstrap 95% CIs & Two-Sided p-Values for VeriEEG v3 (All 9 Datasets).

Computes exact stratified paired bootstrap confidence intervals (resampling within each dataset & class
preserving exact dataset weights) across:
  - VeriEEG v3 Stage 1 (Direct), Stage 2 (Direct / CoT), Stage 3 Final (Direct / CoT)
  - Paired significance tests of VeriEEG v3 Stage 3 (Direct & Reasoning) vs:
      * Matched Encoder-LLM hybrids (`LaBraM + Qwen3.5-4B`, `CBraMod + Qwen3.5-4B`)
      * Base Zero-Shot `Qwen3.5-4B`
      * Stage 2 Reasoning -> Stage 3 Reasoning (GRPO lift p-value!)
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

from rewards_v3 import parse_prediction_v3

V3_OUT = os.path.join(REPO_ROOT, "outputs", "route2_v3")
TEST_META = os.path.join(REPO_ROOT, "data", "route2_v3", "test_meta.jsonl")

INDOM_TASKS = ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd")
ZSHOT_TASKS = ("chbmit", "siena", "sleepedf")
ALL9_TASKS = INDOM_TASKS + ZSHOT_TASKS


def load_correct_map(preds_path: str, meta_by_id: Dict[str, Dict]) -> Dict[str, int]:
    out = {}
    for line in open(preds_path):
        d = json.loads(line)
        gt = meta_by_id[d["id"]]
        pr = parse_prediction_v3(gt["task"], d["text"])
        out[d["id"]] = 1 if (pr["valid"] and pr["pred"] == gt["label"]) else 0
    return out


def bootstrap_means(corr_map: Dict[str, int], groups: Dict[str, Dict[str, List[str]]],
                    B: int = 10000, seed: int = 42) -> Dict[str, np.ndarray]:
    """Stratified bootstrap preserving exact task x class macro-average bAcc definition."""
    rng = np.random.default_rng(seed)
    task_boots = {}
    for task, cls_map in groups.items():
        cls_boots = []
        for cls, ids in cls_map.items():
            arr = np.array([corr_map[i] for i in ids], dtype=np.float64)
            idx = rng.integers(0, len(arr), size=(B, len(arr)))
            cls_boots.append(arr[idx].mean(axis=1) * 100.0)
        task_boots[task] = np.mean(cls_boots, axis=0)
    res = dict(task_boots)
    res["mean_indomain_6"] = np.mean([task_boots[t] for t in INDOM_TASKS], axis=0)
    res["mean_zeroshot_3"] = np.mean([task_boots[t] for t in ZSHOT_TASKS], axis=0)
    res["mean_all_9"] = np.mean([task_boots[t] for t in ALL9_TASKS], axis=0)
    res["mean_legacy_4"] = np.mean([task_boots[t] for t in ("tusz", "hmc", "tuab", "chbmit")], axis=0)
    return res


def bootstrap_paired_diff(map_a: Dict[str, int], map_b: Dict[str, int],
                          groups: Dict[str, Dict[str, List[str]]],
                          B: int = 10000, seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    diff_t = {}
    for task, cls_map in groups.items():
        c_diffs = []
        for cls, ids in cls_map.items():
            a = np.array([map_a[i] for i in ids], dtype=np.float64)
            b = np.array([map_b[i] for i in ids], dtype=np.float64)
            idx = rng.integers(0, len(a), size=(B, len(a)))
            c_diffs.append((a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0)
        diff_t[task] = np.mean(c_diffs, axis=0)

    out = {}
    for k, arr in [
        ("mean_indomain_6", np.mean([diff_t[t] for t in INDOM_TASKS], axis=0)),
        ("mean_zeroshot_3", np.mean([diff_t[t] for t in ZSHOT_TASKS], axis=0)),
        ("mean_all_9", np.mean([diff_t[t] for t in ALL9_TASKS], axis=0)),
        ("mean_legacy_4", np.mean([diff_t[t] for t in ("tusz", "hmc", "tuab", "chbmit")], axis=0)),
    ]:
        p_pos = float(np.mean(arr <= 0.0))
        p_neg = float(np.mean(arr >= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        out[k] = {
            "delta_pp": round(float(np.mean(arr)), 2),
            "ci95": [round(float(np.percentile(arr, 2.5)), 2), round(float(np.percentile(arr, 97.5)), 2)],
            "p_two_sided": float(p_two),
        }
    return out


def main():
    meta = [json.loads(l) for l in open(TEST_META)]
    meta_by_id = {r["id"]: r for r in meta}
    groups: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for r in meta:
        groups[r["task"]][str(r["label"])].append(r["id"])

    models = {
        "qwen35_4b_0shot": os.path.join(V3_OUT, "eval_zeroshot_qwen35_4b", "predictions.jsonl"),
        "labram_qwen35_4b": os.path.join(V3_OUT, "baselines_hybrid", "labram_qwen35_4b_v3", "predictions.jsonl"),
        "cbramod_qwen35_4b": os.path.join(V3_OUT, "baselines_hybrid", "cbramod_qwen35_4b_v3", "predictions.jsonl"),
        "verieeg_s1_direct": os.path.join(V3_OUT, "eval_s1_direct", "predictions.jsonl"),
        "verieeg_s2_direct": os.path.join(V3_OUT, "eval_s2_direct", "predictions.jsonl"),
        "verieeg_s2_cot": os.path.join(V3_OUT, "eval_s2_cot", "predictions.jsonl"),
        "verieeg_s3_direct": os.path.join(V3_OUT, "eval_s3_r3_direct", "predictions.jsonl"),
        "verieeg_s3_cot": os.path.join(V3_OUT, "eval_s3_r3_cot", "predictions.jsonl"),
    }

    cmaps = {k: load_correct_map(p, meta_by_id) for k, p in models.items() if os.path.exists(p)}
    report = {"n_bootstrap": 10000, "cis": {}, "paired_tests": {}}

    print("=== 10,000-RESAMPLE STRATIFIED BOOTSTRAP 95% CIs (ALL 9 DATASETS) ===")
    for name, cmap in cmaps.items():
        bm = bootstrap_means(cmap, groups, B=10000, seed=42)
        report["cis"][name] = {}
        for k in ("mean_indomain_6", "mean_zeroshot_3", "mean_all_9", "mean_legacy_4"):
            report["cis"][name][k] = {
                "mean": round(float(np.mean(bm[k])), 2),
                "ci95": [round(float(np.percentile(bm[k], 2.5)), 2), round(float(np.percentile(bm[k], 97.5)), 2)],
            }
        c = report["cis"][name]
        print(f"  {name:20s} | InD6={c['mean_indomain_6']['mean']:5.2f} {c['mean_indomain_6']['ci95']} | "
              f"0Sh3={c['mean_zeroshot_3']['mean']:5.2f} {c['mean_zeroshot_3']['ci95']} | "
              f"All9={c['mean_all_9']['mean']:5.2f} {c['mean_all_9']['ci95']}")

    pairs = [
        ("verieeg_s3_cot", "labram_qwen35_4b"),
        ("verieeg_s3_direct", "labram_qwen35_4b"),
        ("verieeg_s3_cot", "cbramod_qwen35_4b"),
        ("verieeg_s3_direct", "cbramod_qwen35_4b"),
        ("verieeg_s3_cot", "verieeg_s2_cot"),
        ("verieeg_s3_cot", "qwen35_4b_0shot"),
    ]
    print("\n=== PAIRED BOOTSTRAP SIGNIFICANCE TESTS ===")
    for a_name, b_name in pairs:
        if a_name in cmaps and b_name in cmaps:
            res = bootstrap_paired_diff(cmaps[a_name], cmaps[b_name], groups, B=10000, seed=42)
            key = f"{a_name}_vs_{b_name}"
            report["paired_tests"][key] = res
            print(f"  {key}:")
            for mk in ("mean_all_9", "mean_zeroshot_3", "mean_legacy_4"):
                d = res[mk]
                print(f"    {mk:15s}: delta={d['delta_pp']:+6.2f} pp, 95%CI={d['ci95']}, p={d['p_two_sided']:.4g}")

    out_p = os.path.join(V3_OUT, "stats_bootstrap_v3.json")
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
