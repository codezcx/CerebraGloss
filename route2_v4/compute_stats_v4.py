"""10,000-Resample Stratified Paired Bootstrap 95% CIs & Two-Sided p-Values for VeriEEG v4 vs v3 & Baselines."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

from compute_stats_v3 import bootstrap_means, bootstrap_paired_diff, load_correct_map

V3_OUT = os.path.join(REPO_ROOT, "outputs", "route2_v3")
V4_OUT = os.path.join(REPO_ROOT, "outputs", "route2_v4")
TEST_META = os.path.join(REPO_ROOT, "data", "route2_v4", "test_meta.jsonl")


def main():
    meta = [json.loads(l) for l in open(TEST_META)]
    meta_by_id = {r["id"]: r for r in meta}
    groups: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for r in meta:
        groups[r["task"]][str(r["label"])].append(r["id"])

    models = {
        "qwen35_4b_0shot": os.path.join(V3_OUT, "eval_zeroshot_qwen35_4b", "predictions.jsonl"),
        "cbramod_qwen35_4b": os.path.join(V3_OUT, "baselines_hybrid", "cbramod_qwen35_4b_v3", "predictions.jsonl"),
        "labram_qwen35_4b": os.path.join(V3_OUT, "baselines_hybrid", "labram_qwen35_4b_v3", "predictions.jsonl"),
        "v3_s1_direct": os.path.join(V3_OUT, "eval_s1_direct", "predictions.jsonl"),
        "v3_s3_direct": os.path.join(V3_OUT, "eval_s3_r3_direct", "predictions.jsonl"),
        "v3_s3_cot": os.path.join(V3_OUT, "eval_s3_r3_cot", "predictions.jsonl"),
        "v4_s1_direct": os.path.join(V4_OUT, "eval_s1_direct", "predictions.jsonl"),
        "v4_s2_direct": os.path.join(V4_OUT, "eval_s2_direct", "predictions.jsonl"),
        "v4_s2_cot": os.path.join(V4_OUT, "eval_s2_cot", "predictions.jsonl"),
        "v4_s3_r2_direct": os.path.join(V4_OUT, "eval_s3_r2_direct", "predictions.jsonl"),
        "v4_s3_r2_cot": os.path.join(V4_OUT, "eval_s3_r2_cot", "predictions.jsonl"),
        "v4_s3_r3_direct": os.path.join(V4_OUT, "eval_s3_r3_direct", "predictions.jsonl"),
        "v4_s3_r3_cot": os.path.join(V4_OUT, "eval_s3_r3_cot", "predictions.jsonl"),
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
        print(f"  {name:18s} | InD6={c['mean_indomain_6']['mean']:5.2f} {c['mean_indomain_6']['ci95']} | "
              f"0Sh3={c['mean_zeroshot_3']['mean']:5.2f} {c['mean_zeroshot_3']['ci95']} | "
              f"All9={c['mean_all_9']['mean']:5.2f} {c['mean_all_9']['ci95']}")

    pairs = [
        ("v4_s3_r3_cot", "v3_s3_cot"),
        ("v4_s3_r3_direct", "v3_s3_direct"),
        ("v4_s1_direct", "v3_s1_direct"),
        ("v4_s3_r3_cot", "labram_qwen35_4b"),
        ("v4_s3_r3_direct", "labram_qwen35_4b"),
        ("v4_s3_r3_cot", "cbramod_qwen35_4b"),
        ("v4_s3_r3_cot", "v4_s2_cot"),
        ("v4_s3_r3_cot", "v4_s1_direct"),
        ("v4_s3_r3_cot", "qwen35_4b_0shot"),
    ]
    print("\n=== PAIRED BOOTSTRAP SIGNIFICANCE TESTS ===")
    for a_name, b_name in pairs:
        if a_name in cmaps and b_name in cmaps:
            res = bootstrap_paired_diff(cmaps[a_name], cmaps[b_name], groups, B=10000, seed=42)
            key = f"{a_name}_vs_{b_name}"
            report["paired_tests"][key] = res
            print(f"  {key}:")
            for mk in ("mean_all_9", "mean_indomain_6", "mean_zeroshot_3", "mean_legacy_4"):
                d = res[mk]
                print(f"    {mk:15s}: delta={d['delta_pp']:+6.2f} pp, 95%CI={d['ci95']}, p={d['p_two_sided']:.4g}")

    out_p = os.path.join(V4_OUT, "stats_bootstrap_v4.json")
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
