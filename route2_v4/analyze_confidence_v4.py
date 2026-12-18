"""Real-Data Clinical Confidence, Dual-Mode Cascade, Patient-Level Aggregation, & CoT Consistency Audit for VeriEEG v4."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Dict

import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v4"))

from rewards_v3 import parse_prediction_v3
from rewards_v4 import check_think_answer_consistent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v4", "test_meta.jsonl"))
    ap.add_argument("--direct-preds", default=os.path.join(REPO_ROOT, "outputs", "route2_v4", "cal_s3_direct_preds.jsonl"))
    ap.add_argument("--cot-preds", default=os.path.join(REPO_ROOT, "outputs", "route2_v4", "cal_s3_cot_preds.jsonl"))
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "outputs", "route2_v4", "confidence_analysis_v4.json"))
    a = ap.parse_args()

    meta_by_id = {r["id"]: r for r in (json.loads(l) for l in open(a.meta))}
    dir_rows = [json.loads(l) for l in open(a.direct_preds)]
    cot_rows = {d["id"]: d for d in (json.loads(l) for l in open(a.cot_preds))}
    for r in dir_rows:
        r["label"] = meta_by_id[r["id"]]["label"]
        r["patient"] = meta_by_id[r["id"]]["patient"]

    report: Dict = {}

    # 1. Neurophysiological Grey-Zone Uncertainty Enrichment
    grey = {}
    for task in ("hmc", "sleepedf", "tuev", "adftd"):
        by_lbl = defaultdict(list)
        for r in dir_rows:
            if r["task"] == task:
                by_lbl[str(r["label"])].append((r["prob"], r["correct"]))
        if not by_lbl:
            continue
        grey[task] = {
            lbl: {
                "n": len(vals),
                "mean_conf": round(float(np.mean([v[0] for v in vals])), 4),
                "median_conf": round(float(np.median([v[0] for v in vals])), 4),
                "acc_pct": round(float(np.mean([v[1] for v in vals])) * 100, 2),
                "low_conf_frac_lt85": round(float(np.mean([v[0] < 0.85 for v in vals])) * 100, 2),
            }
            for lbl, vals in sorted(by_lbl.items())
        }
        if task in ("hmc", "sleepedf") and "N1" in by_lbl and "N3" in by_lbl:
            _, pval = mannwhitneyu([v[0] for v in by_lbl["N1"]], [v[0] for v in by_lbl["N3"]], alternative="less")
            grey[task]["mannwhitney_N1_lt_N3_p"] = float(pval)
    report["neurophysiological_grey_zone"] = grey

    # 2. Cross-Hospital Domain Shift Calibration
    in_p = [r["prob"] for r in dir_rows if r["task"] not in ("chbmit", "siena", "sleepedf")]
    zs_p = [r["prob"] for r in dir_rows if r["task"] in ("chbmit", "siena", "sleepedf")]
    _, pval_ood = mannwhitneyu(zs_p, in_p, alternative="less")
    report["domain_shift_uncertainty"] = {
        "indomain_mean_conf": round(float(np.mean(in_p)), 4),
        "zeroshot_mean_conf": round(float(np.mean(zs_p)), 4),
        "indomain_frac_lt85": round(float(np.mean([x < 0.85 for x in in_p])) * 100, 2),
        "zeroshot_frac_lt85": round(float(np.mean([x < 0.85 for x in zs_p])) * 100, 2),
        "mannwhitney_zeroshot_lt_indomain_p": float(pval_ood),
    }

    # 3. Dual-Mode Confidence-Gated Cascade (Direct -> Reasoning)
    paired = [(r, cot_rows[r["id"]]) for r in dir_rows if r["id"] in cot_rows]
    probs = np.array([r["prob"] for r, _ in paired], dtype=np.float64)
    dir_ok = np.array([r["correct"] for r, _ in paired], dtype=np.int32)
    cot_ok = np.array([c["correct"] for _, c in paired], dtype=np.int32)
    total_err = int(np.sum(dir_ok == 0))

    cascade = []
    for esc_pct in (0, 10, 20, 30, 40, 50, 100):
        if esc_pct == 0:
            esc = np.zeros(len(paired), dtype=bool)
            thr = 0.0
        elif esc_pct == 100:
            esc = np.ones(len(paired), dtype=bool)
            thr = 1.0
        else:
            thr = float(np.quantile(probs, esc_pct / 100.0))
            esc = probs <= thr
        casc_ok = np.where(esc, cot_ok, dir_ok)
        caught_err = int(np.sum((dir_ok == 0) & esc))
        cascade.append({
            "escalated_pct": round(float(np.mean(esc)) * 100, 2),
            "prob_threshold": round(thr, 4),
            "retained_direct_acc": round(float(np.mean(dir_ok[~esc])) * 100, 2) if np.any(~esc) else 100.0,
            "escalated_direct_acc": round(float(np.mean(dir_ok[esc])) * 100, 2) if np.any(esc) else 0.0,
            "escalated_cot_acc": round(float(np.mean(cot_ok[esc])) * 100, 2) if np.any(esc) else 0.0,
            "cascade_total_acc": round(float(np.mean(casc_ok)) * 100, 2),
            "error_capture_rate_pct": round(caught_err / max(1, total_err) * 100, 2),
        })
    report["dual_mode_cascade"] = cascade

    # 4. Patient-Level Multi-Window Clinical Aggregation (ADFTD, TUAB, EEGMAT)
    pat_agg = {}
    for mode_name, src in (("direct", {r["id"]: r for r in dir_rows}), ("cot", cot_rows)):
        pat_agg[mode_name] = {}
        for task in ("adftd", "tuab", "eegmat"):
            by_pat = defaultdict(list)
            for iid, m in meta_by_id.items():
                if m["task"] != task or iid not in src:
                    continue
                by_pat[(m["patient"], str(m["label"]))].append((src[iid]["pred"], float(src[iid].get("prob", 1.0))))
            # Majority vote & confidence-weighted vote per (patient, true_label)
            by_cls_ok = defaultdict(list)
            for (pat, gt_lbl), votes in by_pat.items():
                w_cnt = defaultdict(float)
                for pr, w in votes:
                    if pr is not None:
                        w_cnt[str(pr)] += w
                pred_pat = max(w_cnt.items(), key=lambda x: x[1])[0] if w_cnt else "UNK"
                by_cls_ok[gt_lbl].append(1 if pred_pat == gt_lbl else 0)
            cls_rec = {k: round(float(np.mean(v)) * 100, 2) for k, v in sorted(by_cls_ok.items())}
            pat_bacc = round(float(np.mean(list(cls_rec.values()))), 2) if cls_rec else 0.0
            n_pats = sum(len(v) for v in by_cls_ok.values())
            pat_agg[mode_name][task] = {"n_patients": n_pats, "patient_bacc": pat_bacc, "per_class_recall": cls_rec}
    report["patient_level_aggregation"] = pat_agg

    # 5. CoT Think-Answer Consistency Audit (verifying Polarity Consistency Gate eliminated v3's 10.6% divergence!)
    cons = {}
    tot_pos, tot_pos_incon, tot_neg, tot_neg_incon = 0, 0, 0, 0
    think_words = []
    for iid, c in cot_rows.items():
        task = c["task"]
        parsed = parse_prediction_v3(task, c["text"])
        if parsed["think"]:
            think_words.append(len(parsed["think"].split()))
        ok = check_think_answer_consistent(task, parsed)
        if task in ("tusz", "chbmit", "siena"):
            if parsed["pred"] == 1:
                tot_pos += 1
                if not ok:
                    tot_pos_incon += 1
            elif parsed["pred"] == 0:
                tot_neg += 1
                if not ok:
                    tot_neg_incon += 1
        cons.setdefault(task, {"n": 0, "inconsistent": 0})
        cons[task]["n"] += 1
        if not ok:
            cons[task]["inconsistent"] += 1
    think_words.sort()
    report["cot_consistency_audit"] = {
        "seizure_pos_contradiction_pct": round(100.0 * tot_pos_incon / max(1, tot_pos), 2),
        "seizure_pos_counts": f"{tot_pos_incon}/{tot_pos}",
        "seizure_neg_contradiction_pct": round(100.0 * tot_neg_incon / max(1, tot_neg), 2),
        "seizure_neg_counts": f"{tot_neg_incon}/{tot_neg}",
        "all_tasks": cons,
        "think_words_median": think_words[len(think_words) // 2] if think_words else 0,
        "think_words_mean": round(float(np.mean(think_words)), 1) if think_words else 0.0,
    }

    with open(a.out_json, "w") as f:
        json.dump(report, f, indent=2)

    print("\n===== VERIEEG v4 CONFIDENCE, CASCADE, PATIENT-AGG & CONSISTENCY AUDIT =====")
    for t, d in grey.items():
        print(f"  [Grey {t}] " + " | ".join(f"{k}: conf={v['mean_conf']:.3f} acc={v['acc_pct']:.1f}%" for k, v in d.items() if isinstance(v, dict)))
        if "mannwhitney_N1_lt_N3_p" in d:
            print(f"    -> Mann-Whitney U (N1 < N3): p = {d['mannwhitney_N1_lt_N3_p']:.2e}")
    print("  [Dual-Mode Cascade]:")
    for c in cascade:
        print(f"    esc={c['escalated_pct']:5.1f}% (thr={c['prob_threshold']:.3f}) | ret={c['retained_direct_acc']:5.2f}% | "
              f"err_caught={c['error_capture_rate_pct']:5.1f}% | total={c['cascade_total_acc']:5.2f}% "
              f"(esc_dir={c['escalated_direct_acc']:5.1f}% -> cot={c['escalated_cot_acc']:5.1f}%)")
    print("  [Patient-Level Multi-Window Aggregation]:")
    for mode_name, d in pat_agg.items():
        print(f"    {mode_name:6s}: " + " | ".join(f"{t}={v['patient_bacc']:.2f}% (n={v['n_patients']})" for t, v in d.items()))
    ca = report["cot_consistency_audit"]
    print(f"  [CoT Consistency Gate]: pos_seizure_contradiction={ca['seizure_pos_counts']} ({ca['seizure_pos_contradiction_pct']}%) | "
          f"neg={ca['seizure_neg_counts']} ({ca['seizure_neg_contradiction_pct']}%) | think_words median={ca['think_words_median']} mean={ca['think_words_mean']}")


if __name__ == "__main__":
    main()
