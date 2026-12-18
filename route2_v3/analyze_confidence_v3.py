"""Real-Data Clinical Confidence & Dual-Mode Cascade Analyses for VeriEEG v3 (ZERO Synthetic Data!).

Computes three rigorous, reviewer-proof analyses from real EEG predictions & single-pass logprob confidence:
  1. Neurophysiological Grey-Zone & Real-Artifact Uncertainty Enrichment:
     - On HMC & SleepEDF (0-shot): Does VeriEEG assign significantly lower confidence to clinically
       ambiguous transition stage N1 (human inter-rater kappa ~0.46) than well-defined N3/W?
     - On TUEV: Per-class confidence vs accuracy across real spikes (spsw/gped/pled) & real artifacts (eyem/artf).
     - In-Domain vs Zero-Shot OOD External Hospitals (CHB-MIT, Siena, SleepEDF): Does confidence naturally
       drop under genuine cross-hospital / cross-montage domain shift?
  2. Dual-Mode Confidence-Gated Adaptive Cascade (Direct -> Reasoning Escalation):
     - Fast Direct mode answers high-confidence windows (p >= theta); ONLY uncertain windows (p < theta)
       escalate to interpretable 4-step Reasoning mode (or clinician review)!
     - Evaluates accuracy, latency/token savings, and clinical triage error-catch rate vs escalation budget.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np
from scipy.stats import mannwhitneyu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct-preds", required=True, help="cal_s3_direct_preds.jsonl")
    ap.add_argument("--cot-preds", required=True, help="cal_s3_cot_preds.jsonl")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    dir_rows = [json.loads(l) for l in open(a.direct_preds)]
    cot_rows = {d["id"]: d for d in (json.loads(l) for l in open(a.cot_preds))}

    report: Dict = {}

    # 1. Neurophysiological Grey-Zone Uncertainty Enrichment (HMC, SleepEDF, TUEV, ADFTD)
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
            p_n1 = [v[0] for v in by_lbl["N1"]]
            p_n3 = [v[0] for v in by_lbl["N3"]]
            _, pval = mannwhitneyu(p_n1, p_n3, alternative="less")
            grey[task]["mannwhitney_N1_lt_N3_p"] = float(pval)
    report["neurophysiological_grey_zone"] = grey

    # 2. Genuine Cross-Hospital Domain Shift Calibration (In-Domain vs Zero-Shot OOD)
    in_p = [r["prob"] for r in dir_rows if r["task"] not in ("chbmit", "siena", "sleepedf")]
    zs_p = [r["prob"] for r in dir_rows if r["task"] in ("chbmit", "siena", "sleepedf")]
    if in_p and zs_p:
        _, pval_ood = mannwhitneyu(zs_p, in_p, alternative="less")
        report["domain_shift_uncertainty"] = {
            "indomain_mean_conf": round(float(np.mean(in_p)), 4),
            "zeroshot_mean_conf": round(float(np.mean(zs_p)), 4),
            "indomain_frac_lt85": round(float(np.mean([x < 0.85 for x in in_p])) * 100, 2),
            "zeroshot_frac_lt85": round(float(np.mean([x < 0.85 for x in zs_p])) * 100, 2),
            "mannwhitney_zeroshot_lt_indomain_p": float(pval_ood),
        }

    # 3. Dual-Mode Confidence-Gated Cascade & Clinician Escalation Triage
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
        retained_acc = float(np.mean(dir_ok[~esc])) * 100 if np.any(~esc) else 100.0
        esc_acc_dir = float(np.mean(dir_ok[esc])) * 100 if np.any(esc) else 0.0
        esc_acc_cot = float(np.mean(cot_ok[esc])) * 100 if np.any(esc) else 0.0
        cascade.append({
            "escalated_pct": round(float(np.mean(esc)) * 100, 2),
            "prob_threshold": round(thr, 4),
            "retained_direct_acc": round(retained_acc, 2),
            "escalated_direct_acc": round(esc_acc_dir, 2),
            "escalated_cot_acc": round(esc_acc_cot, 2),
            "cascade_total_acc": round(float(np.mean(casc_ok)) * 100, 2),
            "error_capture_rate_pct": round(caught_err / max(1, total_err) * 100, 2),
        })
    report["dual_mode_cascade"] = cascade

    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(report, f, indent=2)

    print("\n===== REAL-DATA CLINICAL CONFIDENCE & CASCADE ANALYSIS =====")
    for t, d in grey.items():
        print(f"  [Grey-Zone {t}] " + " | ".join(f"{k}: conf={v['mean_conf']:.3f} acc={v['acc_pct']:.1f}%" for k, v in d.items() if isinstance(v, dict)))
        if "mannwhitney_N1_lt_N3_p" in d:
            print(f"    -> Mann-Whitney U (N1 < N3 conf): p = {d['mannwhitney_N1_lt_N3_p']:.2e}")
    if "domain_shift_uncertainty" in report:
        ds = report["domain_shift_uncertainty"]
        print(f"  [OOD Shift] InDom conf={ds['indomain_mean_conf']:.4f} (<0.85: {ds['indomain_frac_lt85']:.1f}%) vs "
              f"0Shot conf={ds['zeroshot_mean_conf']:.4f} (<0.85: {ds['zeroshot_frac_lt85']:.1f}%) | p={ds['mannwhitney_zeroshot_lt_indomain_p']:.2e}")
    print("  [Dual-Mode Cascade / Clinician Triage]:")
    for c in cascade:
        print(f"    esc={c['escalated_pct']:5.1f}% (thr={c['prob_threshold']:.3f}) | retained_acc={c['retained_direct_acc']:5.2f}% | "
              f"err_caught={c['error_capture_rate_pct']:5.1f}% | cascade_acc={c['cascade_total_acc']:5.2f}% "
              f"(esc_dir={c['escalated_direct_acc']:5.1f}% -> esc_cot={c['escalated_cot_acc']:5.1f}%)")


if __name__ == "__main__":
    main()
