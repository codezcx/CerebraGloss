"""Build Clean 9-Dataset VeriEEG v3 Benchmark Suite (`data/route2_v3/`).

100% REAL EEG DATA — ZERO synthetic corrupted windows, ZERO prompt-tau artifacts!
Enforces STRICT GLOBAL CROSS-CORPUS PATIENT-DISJOINT ZERO-LEAKAGE across ALL TUH corpora
(TUSZ + TUAB + TUEV), HMC, EEGMAT, ADFTD, plus 100% unseen external zero-shot hospitals
(CHB-MIT pediatric epilepsy, Siena adult epilepsy, SleepEDF 2-ch sleep staging).

Training Corpora (6 supervised):
  1. TUSZ   (19-ch, 10s, US 60Hz)  : Reused from route2_full after dropping 7 TUAB-test overlap patients
  2. HMC    (4-ch,  30s, EU 50Hz)  : Reused from route2_full (125 train vs 26 eval subjects)
  3. TUAB   (19-ch, 10s, US 60Hz)  : Reused from route2_full after dropping 7 TUSZ-test overlap patients
  4. TUEV   (19-ch,  5s, US 60Hz)  : Official v2.0.1 train (290 pats) vs eval (80 pats), 6 classes
  5. EEGMAT (19-ch,  5s, EU 50Hz)  : Subject00..27 train (28 subs) vs Subject28..35 eval (8 subs), 2 classes
  6. ADFTD  (19-ch, 10s, EU 50Hz)  : Stratified 68 train vs 20 eval patients (8 AD, 5 FTD, 7 CN), 3 classes

Zero-Shot External Hospital Test Corpora (3 unseen, 0 train windows):
  7. CHB-MIT  (18-ch bipolar, 10s) : Reused from route2_v2 test (281 pediatric seizure/bg windows)
  8. SleepEDF (2-ch pure EEG, 30s) : PhysioNet Sleep-EDF Expanded (500 epochs: 100 x 5 AASM stages)
  9. Siena    (19-ch 10-20,  10s)  : PhysioNet Siena Scalp EEG (300 adult seizure/bg windows across all 14 patients)

Supports `--mode main` (builds all 8 local datasets immediately so 8xH100 training starts with zero wait)
and `--mode append_siena` (appends the 300 zero-shot Siena test windows once EDF downloads complete).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import mne
import numpy as np

mne.set_log_level("ERROR")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))

from dual_view import extract_dsp_features, format_dsp_caption, render_dual_view
from build_pilot_data import FS, PAD_S, STD19, STD19_SET, _parse_std19, _clinical_filter, _resample_200

OUT_ROOT = os.path.join(REPO_ROOT, "data", "route2_v3")
V2_FULL_TRAIN = os.path.join(REPO_ROOT, "data", "route2_full", "train_meta.jsonl")
V2_TEST_META = os.path.join(REPO_ROOT, "data", "route2_v2", "test_meta.jsonl")

TUEV_DIR = "/inspire/hdd/global_user/zhangchenxi-253108310322/mne_data/tuh/tuh_eeg_events/v2.0.1/edf"
EEGMAT_DIR = "/inspire/hdd/global_user/zhangchenxi-253108310322/mne_data/EEGMat"
ADFTD_DIR = "/inspire/dataset/neural-bench/v1/Miltiadous2023Dice/download"
SLEEPEDF_DIR = "/inspire/dataset/neural-bench/v1/Kemp2000Analysis/physionet-sleep-data"
SIENA_DIR = "/inspire/hdd/global_user/zhangchenxi-253108310322/mne_data/siena"

TUEV_MAP = {1: "spsw", 2: "gped", 3: "pled", 4: "eyem", 5: "artf", 6: "bckg"}
ADFTD_MAP = {"A": "ad", "F": "ftd", "C": "cn"}
SLEEPEDF_STAGE_MAP = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}


def _shard_dir(item_id: str) -> str:
    h = int(hashlib.md5(item_id.encode("utf-8")).hexdigest()[:4], 16) % 100
    return f"{h:02d}"


def _open_raw(path: str, task: str):
    if task == "adftd":
        try:
            return mne.io.read_raw_eeglab(path, preload=False, verbose=False)
        except Exception:
            return mne.io.read_raw_eeglab(path, preload=True, verbose=False)
    return mne.io.read_raw_edf(path, preload=False, verbose=False)


def _extract_window_v3(raw: mne.io.BaseRaw, task: str, t0_s: float, dur_s: float) -> Tuple[Optional[np.ndarray], Optional[List[str]]]:
    orig_fs = float(raw.info["sfreq"])
    n_times = raw.n_times
    win_samples = int(round(dur_s * FS))

    req_s0 = int(round(t0_s * orig_fs))
    req_s1 = int(round((t0_s + dur_s) * orig_fs))
    if req_s0 < 0 or req_s1 > n_times:
        return None, None

    pad_samp = int(round(PAD_S * orig_fs))
    read_s0 = max(0, req_s0 - pad_samp)
    read_s1 = min(n_times, req_s1 + pad_samp)
    left_pad_s = (req_s0 - read_s0) / orig_fs

    if task in ("tuev", "eegmat", "adftd", "siena"):
        notch_hz = 60.0 if task == "tuev" else 50.0
        name_map = {}
        for idx, ch in enumerate(raw.ch_names):
            std = _parse_std19(ch)
            if std is not None and std not in name_map:
                name_map[std] = idx
        if len(name_map) < 16:
            return None, None
        present_std = [c for c in STD19 if c in name_map]
        picks = [name_map[c] for c in present_std]
        sub = raw.get_data(picks=picks, start=read_s0, stop=read_s1, units="uV")
        sub = sub - np.mean(sub, axis=0, keepdims=True)
        sub = _resample_200(sub, orig_fs)
        sub = _clinical_filter(sub, FS, notch_hz=notch_hz)
        out_pad = np.zeros((19, sub.shape[1]), dtype=np.float32)
        for row_i, cname in enumerate(present_std):
            out_pad[STD19.index(cname)] = sub[row_i]
        ch_names = STD19
    elif task == "sleepedf":
        ch_idx = {c: i for i, c in enumerate(raw.ch_names)}
        req_chs = ["EEG Fpz-Cz", "EEG Pz-Oz"]
        if not all(c in ch_idx for c in req_chs):
            return None, None
        picks = [ch_idx[c] for c in req_chs]
        sub = raw.get_data(picks=picks, start=read_s0, stop=read_s1, units="uV")
        sub = _resample_200(sub, orig_fs)
        out_pad = _clinical_filter(sub, FS, notch_hz=50.0).astype(np.float32)
        ch_names = ["Fpz-Cz", "Pz-Oz"]
    else:
        return None, None

    c0 = int(round(left_pad_s * FS))
    c1 = c0 + win_samples
    if c1 > out_pad.shape[1]:
        c0 = max(0, out_pad.shape[1] - win_samples)
        c1 = c0 + win_samples
    if c1 - c0 != win_samples:
        return None, None
    return out_pad[:, c0:c1].copy(), ch_names


def _estimate_scale_v3(raw: mne.io.BaseRaw, task: str) -> float:
    dur = raw.n_times / float(raw.info["sfreq"])
    probe_dur = 5.0 if task in ("tuev", "eegmat") else 10.0
    if dur < probe_dur + 4.0:
        return 100.0
    stds = []
    for frac in (0.12, 0.30, 0.50, 0.70, 0.88):
        t_probe = max(0.0, min(dur - probe_dur - 1.0, frac * dur))
        seg, _ = _extract_window_v3(raw, task, t_probe, probe_dur)
        if seg is not None and np.all(np.isfinite(seg)):
            st = float(np.median(np.std(seg, axis=1)))
            if st > 1.0:
                stds.append(st)
    if not stds:
        return 100.0
    rec_std = float(np.median(stds))
    if rec_std < 7.5:
        return 70.0
    if rec_std < 14.5:
        return 100.0
    if rec_std < 21.0:
        return 150.0
    if rec_std < 28.0:
        return 200.0
    return 300.0


def _round_robin_pat(pool: List[Dict], target: int, rng: random.Random, cap: int = 200) -> List[Dict]:
    by_pat = defaultdict(list)
    for x in pool:
        by_pat[x["patient"]].append(x)
    pats = sorted(by_pat.keys())
    rng.shuffle(pats)
    for p in pats:
        rng.shuffle(by_pat[p])
    out = []
    for r_idx in range(cap):
        added = False
        for p in pats:
            if r_idx < len(by_pat[p]):
                out.append(by_pat[p][r_idx])
                added = True
                if len(out) >= target:
                    return out
        if not added:
            break
    return out


# =============================================================================
# Planners for TUEV, EEGMAT, ADFTD, SleepEDF (0-shot), Siena (0-shot)
# =============================================================================
def plan_tuev(seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)

    def _collect_split(sp: str):
        recs = sorted(glob.glob(f"{TUEV_DIR}/{sp}/**/*.rec", recursive=True))
        by_cls = defaultdict(list)
        for rec_p in recs:
            edf_p = rec_p.replace(".rec", ".edf")
            if not os.path.exists(edf_p):
                continue
            pat = os.path.basename(os.path.dirname(rec_p))
            base = os.path.basename(edf_p)[:-4]
            by_span = defaultdict(Counter)
            for line in open(rec_p):
                parts = line.strip().split(",")
                if len(parts) == 4:
                    t0, t1, cid = round(float(parts[1]), 1), round(float(parts[2]), 1), int(parts[3])
                    by_span[(t0, t1)][cid] += 1
            for (t0, t1), cnt in sorted(by_span.items()):
                non_bg = {k: v for k, v in cnt.items() if k != 6}
                cid = max(non_bg.items(), key=lambda x: (x[1], -x[0]))[0] if non_bg else 6
                lbl = TUEV_MAP[cid]
                t_mid = 0.5 * (t0 + t1)
                by_cls[lbl].append({
                    "patient": pat, "base": base, "edf": edf_p, "t_mid": t_mid, "label": lbl,
                })
        return by_cls

    tr_by_cls = _collect_split("train")
    ev_by_cls = _collect_split("eval")

    # Train: shift-augment rare spsw (5x) & eyem (3x), keep all artf, cap major classes at 1800
    tr_plan = []
    for lbl in ("spsw", "gped", "pled", "eyem", "artf", "bckg"):
        items = tr_by_cls[lbl]
        if lbl == "spsw":
            offsets = (-0.8, -0.4, 0.0, 0.4, 0.8)
            for idx, it in enumerate(items):
                for oi, dt in enumerate(offsets):
                    t0_w = it["t_mid"] - 2.5 + dt
                    if t0_w >= 0.5:
                        tr_plan.append({
                            "id": f"tuev_train_{it['base']}_s{idx}_o{oi}",
                            "task": "tuev", "split": "train", "patient": it["patient"],
                            "edf": it["edf"], "t0_s": round(t0_w, 2), "dur_s": 5.0, "label": lbl,
                        })
        elif lbl == "eyem":
            offsets = (-0.5, 0.0, 0.5)
            for idx, it in enumerate(items):
                for oi, dt in enumerate(offsets):
                    t0_w = it["t_mid"] - 2.5 + dt
                    if t0_w >= 0.5:
                        tr_plan.append({
                            "id": f"tuev_train_{it['base']}_e{idx}_o{oi}",
                            "task": "tuev", "split": "train", "patient": it["patient"],
                            "edf": it["edf"], "t0_s": round(t0_w, 2), "dur_s": 5.0, "label": lbl,
                        })
        else:
            picked = _round_robin_pat(items, 1800, rng, cap=250)
            for idx, it in enumerate(picked):
                t0_w = it["t_mid"] - 2.5
                if t0_w >= 0.5:
                    tr_plan.append({
                        "id": f"tuev_train_{it['base']}_{lbl}_{idx}",
                        "task": "tuev", "split": "train", "patient": it["patient"],
                        "edf": it["edf"], "t0_s": round(t0_w, 2), "dur_s": 5.0, "label": lbl,
                    })

    # Eval: all valid spsw (~46) + 80 each of gped/pled/eyem/artf/bckg, enforcing >=2s spacing inside EDF
    ev_plan = []
    for lbl in ("spsw", "gped", "pled", "eyem", "artf", "bckg"):
        items = list(ev_by_cls[lbl])
        if lbl != "spsw":
            # Filter within same EDF to >= 2.5s spacing for non-overlapping diversity
            rng.shuffle(items)
            used_t = defaultdict(list)
            spaced = []
            for it in items:
                if all(abs(it["t_mid"] - t_prev) >= 2.5 for t_prev in used_t[it["edf"]]):
                    used_t[it["edf"]].append(it["t_mid"])
                    spaced.append(it)
            picked = _round_robin_pat(spaced, 80, rng, cap=20)
        else:
            picked = items
        for idx, it in enumerate(picked):
            t0_w = max(0.0, it["t_mid"] - 2.5)
            ev_plan.append({
                "id": f"tuev_eval_{it['base']}_{lbl}_{idx}",
                "task": "tuev", "split": "eval", "patient": it["patient"],
                "edf": it["edf"], "t0_s": round(t0_w, 2), "dur_s": 5.0, "label": lbl,
            })

    print(f"  [plan_tuev] train={len(tr_plan)} ({dict(Counter(x['label'] for x in tr_plan))}) | "
          f"eval={len(ev_plan)} ({dict(Counter(x['label'] for x in ev_plan))})", flush=True)
    return tr_plan, ev_plan


def plan_eegmat() -> Tuple[List[Dict], List[Dict]]:
    tr_plan, ev_plan = [], []
    for s_idx in range(36):
        pat = f"Subject{s_idx:02d}"
        is_eval = (s_idx >= 28)  # 28 train subjects vs 8 eval subjects
        split = "eval" if is_eval else "train"
        for suffix, lbl in (("1", "rest"), ("2", "arithmetic")):
            edf = os.path.join(EEGMAT_DIR, f"{pat}_{suffix}.edf")
            raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
            dur = raw.n_times / float(raw.info["sfreq"])
            if is_eval:
                # 12 strictly non-overlapping 5s windows per class per test subject -> 192 total
                n_w = 12
                max_t0 = dur - 5.5
                starts = np.linspace(1.0, max_t0, n_w) if max_t0 > 1.0 else []
                # Ensure strictly non-overlapping (>= 4.5s apart; for 62s arithmetic, 1..56 gives 5.0s spacing!)
                for wi, t0 in enumerate(starts):
                    ev_plan.append({
                        "id": f"eegmat_eval_{pat}_{lbl}_{wi}",
                        "task": "eegmat", "split": "eval", "patient": pat,
                        "edf": edf, "t0_s": round(float(t0), 2), "dur_s": 5.0, "label": lbl,
                    })
            else:
                # 85 evenly spaced 5s windows per class per train subject -> 28*85 = 2380/class
                n_w = 85
                starts = np.linspace(1.0, dur - 5.5, n_w)
                for wi, t0 in enumerate(starts):
                    tr_plan.append({
                        "id": f"eegmat_train_{pat}_{lbl}_{wi}",
                        "task": "eegmat", "split": "train", "patient": pat,
                        "edf": edf, "t0_s": round(float(t0), 2), "dur_s": 5.0, "label": lbl,
                    })
    print(f"  [plan_eegmat] train={len(tr_plan)} ({dict(Counter(x['label'] for x in tr_plan))}) | "
          f"eval={len(ev_plan)} ({dict(Counter(x['label'] for x in ev_plan))})", flush=True)
    return tr_plan, ev_plan


def plan_adftd(seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    tsv = os.path.join(ADFTD_DIR, "participants.tsv")
    by_grp = defaultdict(list)
    for line in open(tsv).read().strip().splitlines()[1:]:
        parts = line.split("\t")
        pid, grp = parts[0].strip(), parts[3].strip()
        lbl = ADFTD_MAP.get(grp)
        set_p = os.path.join(ADFTD_DIR, pid, "eeg", f"{pid}_task-eyesclosed_eeg.set")
        if lbl and os.path.exists(set_p):
            by_grp[lbl].append((pid, set_p))

    test_quotas = {"ad": 8, "ftd": 5, "cn": 7}  # 20 held-out patients vs 68 train patients
    tr_pats, ev_pats = {}, {}
    for lbl, plist in sorted(by_grp.items()):
        plist = sorted(plist)
        rng.shuffle(plist)
        q = test_quotas[lbl]
        ev_pats[lbl] = plist[:q]
        tr_pats[lbl] = plist[q:]

    def _make_windows(pat_dict, split, target_per_cls, stride_s):
        out = []
        for lbl in ("ad", "ftd", "cn"):
            pool = []
            for pid, set_p in pat_dict[lbl]:
                raw = _open_raw(set_p, "adftd")
                dur = raw.n_times / float(raw.info["sfreq"])
                t0 = 10.0
                wi = 0
                while t0 + 10.5 < dur - 5.0:
                    pool.append({
                        "id": f"adftd_{split}_{pid}_w{wi}",
                        "task": "adftd", "split": split, "patient": pid,
                        "edf": set_p, "t0_s": round(t0, 2), "dur_s": 10.0, "label": lbl,
                    })
                    t0 += stride_s
                    wi += 1
            out.extend(_round_robin_pat(pool, target_per_cls, rng, cap=200))
        return out

    tr_plan = _make_windows(tr_pats, "train", target_per_cls=2000, stride_s=6.0)
    ev_plan = _make_windows(ev_pats, "eval", target_per_cls=100, stride_s=15.0)
    print(f"  [plan_adftd] train={len(tr_plan)} ({dict(Counter(x['label'] for x in tr_plan))}, "
          f"pats={len({x['patient'] for x in tr_plan})}) | eval={len(ev_plan)} "
          f"({dict(Counter(x['label'] for x in ev_plan))}, pats={len({x['patient'] for x in ev_plan})})", flush=True)
    return tr_plan, ev_plan


def plan_sleepedf_zeroshot(n_per_cls: int = 100, seed: int = 46) -> List[Dict]:
    rng = random.Random(seed)
    psgs = sorted(glob.glob(f"{SLEEPEDF_DIR}/*-PSG.edf"))
    hyps = {os.path.basename(h)[:7]: h for h in glob.glob(f"{SLEEPEDF_DIR}/*-Hypnogram.edf")}

    by_cls = defaultdict(list)
    for psg in psgs:
        key7 = os.path.basename(psg)[:7]
        hyp = hyps.get(key7)
        if not hyp:
            continue
        sub = os.path.basename(psg)[:5]  # e.g., SC400
        try:
            ann = mne.read_annotations(hyp)
        except Exception:
            continue
        # Find active sleep span (trim >30 min leading/trailing wake per standard Sleep-EDF protocol)
        sleep_times = [
            (float(o), float(o) + float(d))
            for o, d, desc in zip(ann.onset, ann.duration, ann.description)
            if SLEEPEDF_STAGE_MAP.get(str(desc)) in ("N1", "N2", "N3", "REM")
        ]
        if not sleep_times:
            continue
        t_min = max(0.0, min(s[0] for s in sleep_times) - 1800.0)
        t_max = max(s[1] for s in sleep_times) + 1800.0

        base = os.path.basename(psg)[:-8]
        for o, d, desc in zip(ann.onset, ann.duration, ann.description):
            st = SLEEPEDF_STAGE_MAP.get(str(desc))
            if not st:
                continue
            o_f, d_f = float(o), float(d)
            n_ep = int(d_f // 30.0)
            for k in range(n_ep):
                t0 = o_f + k * 30.0
                if t0 < t_min or t0 + 30.0 > t_max:
                    continue
                by_cls[st].append({
                    "id": f"sleepedf_ext_{base}_t{int(t0)}",
                    "task": "sleepedf", "split": "external_zeroshot", "patient": sub,
                    "edf": psg, "t0_s": t0, "dur_s": 30.0, "label": st,
                })

    out = []
    for st in ("W", "N1", "N2", "N3", "REM"):
        out.extend(_round_robin_pat(by_cls[st], n_per_cls, rng, cap=4))
    print(f"  [plan_sleepedf 0-shot] total={len(out)} ({dict(Counter(x['label'] for x in out))}) | "
          f"unique_subs={len({x['patient'] for x in out})}", flush=True)
    return out


def _parse_hms(s: str) -> int:
    m = re.search(r"(\d{1,2})\s*[:.]\s*(\d{1,2})\s*[:.]\s*(\d{1,2})", s)
    if not m:
        raise ValueError(s)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def plan_siena_zeroshot(n_seiz: int = 150, n_bg: int = 150, seed: int = 47) -> List[Dict]:
    rng = random.Random(seed)
    avail_edfs = {}
    for p in glob.glob(f"{SIENA_DIR}/PN*/*.edf"):
        if os.path.getsize(p) > 10_000_000:
            avail_edfs[os.path.basename(p).upper()] = p

    seiz_by_edf = defaultdict(list)
    pat_by_edf = {}

    for txt_p in sorted(glob.glob(f"{SIENA_DIR}/PN*/Seizures-list-*.txt")):
        pat = os.path.basename(os.path.dirname(txt_p))
        txt = open(txt_p, errors="ignore").read()
        # Global registration fallback (for PN01 where File name & Reg start appear before Seizure n 1)
        m_gf = re.search(r"File\s*name\s*:\s*(\S+)", txt, re.I)
        m_gr = re.search(r"Registration\s*start\s*time\s*:\s*(\d{1,2}\s*[:.]\s*\d{1,2}\s*[:.]\s*\d{1,2})", txt, re.I)
        global_fn = m_gf.group(1).strip() if m_gf else None
        global_rs = _parse_hms(m_gr.group(1)) if m_gr else None

        blocks = re.split(r"Seizure\s+n\s*\d+", txt, flags=re.I)[1:]
        last_fn, last_rs = global_fn, global_rs
        for b in blocks:
            mf = re.search(r"File\s*name\s*:\s*(\S+)", b, re.I)
            mrs = re.search(r"Registration\s*start\s*time\s*:\s*(\d{1,2}\s*[:.]\s*\d{1,2}\s*[:.]\s*\d{1,2})", b, re.I)
            mss = re.search(r"(?m)^\s*(?:Seizure\s+)?start\s*time\s*:\s*(\d{1,2}\s*[:.]\s*\d{1,2}\s*[:.]\s*\d{1,2})", b, re.I)
            mse = re.search(r"(?m)^\s*(?:Seizure\s+)?end\s*time\s*:\s*(\d{1,2}\s*[:.]\s*\d{1,2}\s*[:.]\s*\d{1,2})", b, re.I)
            fn = mf.group(1).strip() if mf else last_fn
            rs = _parse_hms(mrs.group(1)) if mrs else last_rs
            if fn:
                last_fn = fn
            if rs is not None:
                last_rs = rs
            if not (fn and rs is not None and mss and mse):
                continue
            # Normalize known Siena filename typos
            fn_u = fn.upper().replace("PNO", "PN0")
            if fn_u == "PN01.EDF":
                fn_u = "PN01-1.EDF"
            if fn_u == "PN11-.EDF":
                fn_u = "PN11-1.EDF"
            edf_p = avail_edfs.get(fn_u)
            if not edf_p:
                continue
            ss = _parse_hms(mss.group(1))
            se = _parse_hms(mse.group(1))
            if ss < rs:
                ss += 86400
            if se < ss:
                se += 86400
            dur = se - ss
            if dur > 600 and 15 <= (dur - 3600) <= 300:
                dur -= 3600
            if 10 <= dur <= 400:
                seiz_by_edf[edf_p].append((float(ss - rs), float(ss - rs + dur)))
                pat_by_edf[edf_p] = pat

    seiz_pool, bg_pool = [], []
    for edf_p, intervals in sorted(seiz_by_edf.items()):
        pat = pat_by_edf[edf_p]
        base = os.path.basename(edf_p)[:-4]
        try:
            raw = mne.io.read_raw_edf(edf_p, preload=False, verbose=False)
            rec_dur = raw.n_times / float(raw.info["sfreq"])
        except Exception:
            continue
        # Ictal 10s windows (stride 5s across seizures so all patients contribute rich coverage)
        for s_idx, (s0, s1) in enumerate(intervals):
            t = s0
            while t + 10.0 <= min(s1 + 2.0, rec_dur - 2.0):
                seiz_pool.append({
                    "id": f"siena_ext_{base}_sz{s_idx}_t{int(t)}",
                    "task": "siena", "split": "external_zeroshot", "patient": pat,
                    "edf": edf_p, "t0_s": round(t, 2), "dur_s": 10.0, "label": 1,
                })
                t += 5.0
        # Interictal background 10s windows strictly >= 300s away from any seizure
        cand_bg = np.linspace(60.0, max(70.0, rec_dur - 60.0), 40)
        for bi, t0 in enumerate(cand_bg):
            if t0 + 11.0 > rec_dur:
                continue
            if all((t0 + 10.0 < s0 - 300.0) or (t0 > s1 + 300.0) for s0, s1 in intervals):
                bg_pool.append({
                    "id": f"siena_ext_{base}_bg{bi}_t{int(t0)}",
                    "task": "siena", "split": "external_zeroshot", "patient": pat,
                    "edf": edf_p, "t0_s": round(float(t0), 2), "dur_s": 10.0, "label": 0,
                })

    picked_sz = _round_robin_pat(seiz_pool, n_seiz, rng, cap=25)
    picked_bg = _round_robin_pat(bg_pool, n_bg, rng, cap=25)
    out = picked_sz + picked_bg
    print(f"  [plan_siena 0-shot] seiz={len(picked_sz)} + bg={len(picked_bg)} = {len(out)} | "
          f"unique_pats={len({x['patient'] for x in out})} | used_edfs={len(seiz_by_edf)}", flush=True)
    return out


# =============================================================================
# Parallel Renderer Worker
# =============================================================================
def process_file_group(args) -> List[Dict]:
    task, fpath, items = args
    try:
        raw = _open_raw(fpath, task)
    except Exception:
        return []
    dur_rec = raw.n_times / float(raw.info["sfreq"])
    scale_uv = _estimate_scale_v3(raw, task)
    results = []

    for it in items:
        dur_s = float(it.get("dur_s", 10.0))
        t0 = float(it["t0_s"])
        if t0 < 0.0 or t0 + dur_s > dur_rec - 0.2:
            continue
        try:
            seg, ch_names = _extract_window_v3(raw, task, t0, dur_s)
        except Exception:
            continue
        if seg is None or np.std(seg) < 1e-2 or not np.all(np.isfinite(seg)):
            continue

        is_test = (it["split"] != "train")
        shard = _shard_dir(it["id"])
        dual_png = os.path.join(OUT_ROOT, "dual_view", shard, f"{it['id']}.png")
        feats = extract_dsp_features(seg, ch_names, fs=FS)
        if not (os.path.exists(dual_png) and os.path.getsize(dual_png) > 1024):
            render_dual_view(seg, ch_names, dual_png, fs=FS, scale_uv=scale_uv, feats=feats)

        rec = dict(it)
        if is_test:
            npy_path = os.path.join(OUT_ROOT, "npy", f"{it['id']}.npy")
            os.makedirs(os.path.dirname(npy_path), exist_ok=True)
            np.save(npy_path, seg.astype(np.float32))
            rec["npy_path"] = npy_path

        rec["ch_names"] = list(ch_names)
        rec["n_ch"] = len(ch_names)
        rec["dur_s"] = dur_s
        rec["scale_uv"] = scale_uv
        rec["dual_png"] = dual_png
        rec["wave_png"] = dual_png
        rec["is_corrupted"] = False
        rec["dominant_band"] = feats["dominant_band"]
        rec["mean_bands"] = feats["mean_bands"]
        rec["top_energy_channels"] = feats["top_energy_channels"]
        rec["quarter_energy_ratio"] = feats["quarter_energy_ratio"]
        rec["hemispheric_asym"] = feats["hemispheric_asym"]
        rec["dsp_caption"] = format_dsp_caption(feats, ch_names)
        results.append(rec)
    return results


def _render_plan(plan: List[Dict], workers: int) -> List[Dict]:
    groups = defaultdict(list)
    for it in plan:
        groups[(it["task"], it["edf"])].append(it)
    glist = [(t, e, items) for (t, e), items in groups.items()]
    t0 = time.time()
    print(f"Rendering {len(plan)} windows across {len(glist)} recordings using {workers} CPU workers...", flush=True)
    done = []
    with Pool(min(workers, max(1, len(glist)))) as pool:
        for i, res in enumerate(pool.imap_unordered(process_file_group, glist, chunksize=2), 1):
            done.extend(res)
            if i % 100 == 0 or i == len(glist):
                print(f"  files {i:4d}/{len(glist)} -> {len(done):6d} windows ({time.time()-t0:.0f}s)", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "append_siena"], default="main")
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    os.makedirs(OUT_ROOT, exist_ok=True)
    for i in range(100):
        os.makedirs(os.path.join(OUT_ROOT, "dual_view", f"{i:02d}"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "npy"), exist_ok=True)

    train_out = os.path.join(OUT_ROOT, "train_meta.jsonl")
    test_out = os.path.join(OUT_ROOT, "test_meta.jsonl")

    if a.mode == "append_siena":
        print("Appending Siena zero-shot external adult epilepsy test set...", flush=True)
        existing = [json.loads(l) for l in open(test_out) if json.loads(l)["task"] != "siena"]
        siena_plan = plan_siena_zeroshot(n_seiz=150, n_bg=150, seed=a.seed + 5)
        siena_done = _render_plan(siena_plan, workers=min(32, a.workers))
        all_test = existing + siena_done
        with open(test_out, "w") as f:
            for r in all_test:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"DONE append_siena! Added {len(siena_done)} Siena windows -> {test_out} (total {len(all_test)} rows)", flush=True)
        print("  Task counts:", dict(Counter(r["task"] for r in all_test)), flush=True)
        return

    t0 = time.time()
    print("=== Building Clean VeriEEG v3 Dataset Suite (ZERO synthetic corruptions, STRICT global zero-leakage) ===", flush=True)

    # 1. Reuse clean v2 test rows (TUSZ, HMC, TUAB, CHB-MIT 0-shot)
    v2_test_clean = [json.loads(l) for l in open(V2_TEST_META) if not json.loads(l).get("is_corrupted", False)]
    # 2. Plan new datasets (TUEV, EEGMAT, ADFTD, SleepEDF 0-shot)
    tuev_tr, tuev_ev = plan_tuev(seed=a.seed)
    eegmat_tr, eegmat_ev = plan_eegmat()
    adftd_tr, adftd_ev = plan_adftd(seed=a.seed)
    sleepedf_ext = plan_sleepedf_zeroshot(n_per_cls=100, seed=a.seed + 4)

    # 3. GLOBAL CROSS-CORPUS TUH ZERO-LEAKAGE FILTER across TUSZ + TUAB + TUEV!
    tusz_te_p = {r["patient"] for r in v2_test_clean if r["task"] == "tusz"}
    tuab_te_p = {r["patient"] for r in v2_test_clean if r["task"] == "tuab"}
    tuev_ev_p = {r["patient"] for r in tuev_ev}
    all_tuh_test_pats = tusz_te_p | tuab_te_p | tuev_ev_p

    v2_train_raw = [json.loads(l) for l in open(V2_FULL_TRAIN) if not json.loads(l).get("is_corrupted", False)]
    reused_train = []
    dropped_cross = Counter()
    for r in v2_train_raw:
        if r["task"] in ("tusz", "tuab") and r["patient"] in all_tuh_test_pats:
            dropped_cross[r["task"]] += 1
            continue
        reused_train.append(r)

    tuev_tr_clean = [r for r in tuev_tr if r["patient"] not in all_tuh_test_pats]
    dropped_cross["tuev"] = len(tuev_tr) - len(tuev_tr_clean)
    print(f"  [GLOBAL TUH ZERO-LEAKAGE] Dropped cross-corpus test-overlapping train rows: {dict(dropped_cross)}", flush=True)

    # Assert strict zero leakage across ALL corpora
    all_tuh_tr_pats = (
        {r["patient"] for r in reused_train if r["task"] in ("tusz", "tuab")}
        | {r["patient"] for r in tuev_tr_clean}
    )
    assert not (all_tuh_tr_pats & all_tuh_test_pats), "FATAL: TUH cross-corpus leakage!"
    assert not ({r["patient"] for r in reused_train if r["task"] == "hmc"} & {r["patient"] for r in v2_test_clean if r["task"] == "hmc"})
    assert not ({r["patient"] for r in eegmat_tr} & {r["patient"] for r in eegmat_ev})
    assert not ({r["patient"] for r in adftd_tr} & {r["patient"] for r in adftd_ev})
    print(f"  [ZERO-LEAKAGE ASSERT PASSED] TUH_tr={len(all_tuh_tr_pats)} vs TUH_te={len(all_tuh_test_pats)} (overlap=0)", flush=True)

    # 4. Render all new train & test windows in parallel
    new_plan = tuev_tr_clean + eegmat_tr + adftd_tr + tuev_ev + eegmat_ev + adftd_ev + sleepedf_ext
    new_done = _render_plan(new_plan, workers=a.workers)
    new_train = [r for r in new_done if r["split"] == "train"]
    new_test = [r for r in new_done if r["split"] != "train"]

    all_train = reused_train + new_train
    all_test = v2_test_clean + new_test
    random.Random(a.seed).shuffle(all_train)

    with open(train_out, "w") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(test_out, "w") as f:
        for r in all_test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n=== DONE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"  TRAIN ({len(all_train)} rows): {dict(Counter(r['task'] for r in all_train))}", flush=True)
    for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd"):
        print(f"    train {t:7s}: {dict(Counter(str(r['label']) for r in all_train if r['task']==t))}", flush=True)
    print(f"  TEST  ({len(all_test)} rows): {dict(Counter(r['task'] for r in all_test))}", flush=True)
    for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd", "chbmit", "sleepedf"):
        print(f"    test  {t:8s}: {dict(Counter(str(r['label']) for r in all_test if r['task']==t))}", flush=True)


if __name__ == "__main__":
    main()
