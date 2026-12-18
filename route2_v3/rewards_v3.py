"""Clean Strictly [0, 1]-Bounded Verifiable Grounded-GRPO Reward & Parser for VeriEEG v3 (All 9 Tasks).

Reward formulation (zero synthetic corruption, zero prompt-tau):
  - Malformed or incorrect primary clinical decision : 0.00
  - Correct primary clinical decision                : 0.90 + 0.10 * g  (or 1.00 if use_grounding=False)
    where g in [0, 1] is the deterministic visual-evidence grounding score anchored to observable
    electrodes, seizure subtype, dominant spectral band, and electrographic morphology cues.
"""
from __future__ import annotations

import re
from typing import Dict, Set, Tuple

ANS_RE = re.compile(r"<answer\s*>(.*?)</answer\s*>", re.S | re.I)
THINK_RE = re.compile(r"<think\s*>(.*?)</think\s*>", re.S | re.I)

SEIZ_RE = re.compile(r"seizure\s*:\s*(yes|no)", re.I)
TYPE_RE = re.compile(r"type\s*:\s*([a-z]+)", re.I)
CH_RE = re.compile(r"channels?\s*:\s*([A-Za-z0-9\-,\s]+)", re.I)
STAGE_RE = re.compile(r"(?:stage\s*:\s*)?\b(W|WAKE|N1|N2|N3|REM|R)\b", re.I)
STATUS_RE = re.compile(r"(?:status\s*:\s*)?\b(normal|abnormal)\b", re.I)
EVENT_RE = re.compile(r"(?:event\s*:\s*)?\b(spsw|gped|pled|eyem|artf|bckg)\b", re.I)
STATE_RE = re.compile(r"(?:state\s*:\s*)?\b(rest|arithmetic)\b", re.I)
DIAG_RE = re.compile(r"(?:diagnosis\s*:\s*)?\b(ad|ftd|cn)\b", re.I)

STD_ELEC = {
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ",
    "T7", "T8", "P7", "P8",
}
STAGE_NORM = {"WAKE": "W", "W": "W", "N1": "N1", "N2": "N2", "N3": "N3", "REM": "REM", "R": "REM"}
TUEV_CLASSES = ["spsw", "gped", "pled", "eyem", "artf", "bckg"]
ADFTD_CLASSES = ["ad", "ftd", "cn"]
EEGMAT_CLASSES = ["rest", "arithmetic"]


def extract_parts(text: str) -> Tuple[str, str]:
    t = text or ""
    mt = THINK_RE.search(t)
    think = mt.group(1).strip() if mt else ""
    if not think and "</think>" in t:
        think = t.split("</think>", 1)[0].strip()
    ma = ANS_RE.search(t)
    ans = ma.group(1).strip() if ma else ""
    return think, ans


def parse_channels(s: str) -> Set[str]:
    m = CH_RE.search(s or "")
    if not m:
        return set()
    raw = m.group(1).replace(";", ",")
    out = set()
    for tok in raw.split(","):
        tok = tok.strip().upper().split("-")[0].strip()
        if tok and tok != "NONE":
            out.add(tok)
    return out


def mentioned_electrodes(text: str) -> Set[str]:
    up = (text or "").upper()
    return {e for e in STD_ELEC if re.search(rf"\b{e}\b", up)}


def parse_prediction_v3(task: str, text: str) -> Dict:
    """Parse structured prediction from model completion across all 9 v3 tasks."""
    think, ans = extract_parts(text)
    if not ans:
        return {"valid": False, "pred": None, "type": None, "channels": set(), "think": think, "ans": ans}

    if task in ("tusz", "chbmit", "siena"):
        ms = SEIZ_RE.search(ans)
        if not ms:
            return {"valid": False, "pred": None, "type": None, "channels": set(), "think": think, "ans": ans}
        pred = 1 if ms.group(1).lower() == "yes" else 0
        mt = TYPE_RE.search(ans)
        stype = mt.group(1).lower() if mt else None
        chs = parse_channels(ans)
        return {"valid": True, "pred": pred, "type": stype, "channels": chs, "think": think, "ans": ans}

    if task in ("hmc", "sleepedf"):
        ms = STAGE_RE.search(ans)
        if not ms:
            return {"valid": False, "pred": None, "type": None, "channels": set(), "think": think, "ans": ans}
        pred = STAGE_NORM.get(ms.group(1).upper())
        return {"valid": True, "pred": pred, "type": None, "channels": set(), "think": think, "ans": ans}

    if task == "tuab":
        ms = STATUS_RE.search(ans)
        if not ms:
            return {"valid": False, "pred": None, "type": None, "channels": set(), "think": think, "ans": ans}
        return {"valid": True, "pred": ms.group(1).lower(), "type": None, "channels": set(), "think": think, "ans": ans}

    if task == "tuev":
        ms = EVENT_RE.search(ans)
        if not ms:
            return {"valid": False, "pred": None, "type": None, "channels": set(), "think": think, "ans": ans}
        return {"valid": True, "pred": ms.group(1).lower(), "type": None, "channels": set(), "think": think, "ans": ans}

    if task == "eegmat":
        ms = STATE_RE.search(ans)
        if not ms:
            return {"valid": False, "pred": None, "type": None, "channels": set(), "think": think, "ans": ans}
        return {"valid": True, "pred": ms.group(1).lower(), "type": None, "channels": set(), "think": think, "ans": ans}

    if task == "adftd":
        ms = DIAG_RE.search(ans)
        if not ms:
            return {"valid": False, "pred": None, "type": None, "channels": set(), "think": think, "ans": ans}
        return {"valid": True, "pred": ms.group(1).lower(), "type": None, "channels": set(), "think": think, "ans": ans}

    raise ValueError(f"Unknown task: {task}")


def format_gt_answer_v3(row: Dict) -> str:
    task = row["task"]
    if task == "tusz":
        if int(row["label"]) == 1:
            stype = row.get("seizure_type") or "fnsz"
            chs = row.get("seizing_electrodes") or []
            ch_str = ",".join(chs[:8]) if chs else "generalized"
            return f"<answer>seizure: yes; type: {stype}; channels: {ch_str}</answer>"
        return "<answer>seizure: no; type: bckg; channels: none</answer>"
    if task in ("chbmit", "siena"):
        if int(row["label"]) == 1:
            chs = row.get("seizing_electrodes") or []
            ch_str = ",".join(chs[:8]) if chs else "generalized"
            return f"<answer>seizure: yes; channels: {ch_str}</answer>"
        return "<answer>seizure: no; channels: none</answer>"
    if task in ("hmc", "sleepedf"):
        return f"<answer>stage: {row['label']}</answer>"
    if task == "tuab":
        return f"<answer>status: {row['label']}</answer>"
    if task == "tuev":
        return f"<answer>event: {row['label']}</answer>"
    if task == "eegmat":
        return f"<answer>state: {row['label']}</answer>"
    if task == "adftd":
        return f"<answer>diagnosis: {row['label']}</answer>"
    raise ValueError(f"Unsupported task: {task}")


def _grounding_score_v3(task: str, parsed: Dict, gt: Dict) -> float:
    """Verifiable visual-evidence grounding score in [0, 1] (awarded ONLY when primary decision is correct)."""
    think = (parsed.get("think") or "").lower()
    if not think:
        if task == "tusz":
            if int(gt.get("label", 0)) == 1:
                gt_ch = {c.upper().split("-")[0] for c in gt.get("seizing_electrodes", [])}
                pred_ch = parsed.get("channels", set())
                any_ch_hit = 1.0 if (gt_ch & pred_ch) else (0.5 if not gt_ch else 0.0)
                j_ans = len(gt_ch & pred_ch) / len(gt_ch | pred_ch) if (gt_ch and pred_ch) else 0.0
                type_hit = 1.0 if (gt.get("seizure_type") and parsed.get("type") == gt.get("seizure_type")) else 0.0
                return float(max(0.0, min(1.0, 0.40 * any_ch_hit + 0.30 * j_ans + 0.30 * type_hit)))
            return 0.70  # symmetric baseline with positive grounding to prevent Spec/Sens drift
        return 0.50

    dom_band = (gt.get("dominant_band") or "").lower()
    band_hit = 1.0 if (dom_band and dom_band in think) else 0.0
    top_ch = {c.upper().split("-")[0] for c in gt.get("top_energy_channels", [])}
    think_ch = mentioned_electrodes(think)
    ch_hit = 1.0 if (top_ch & think_ch) else 0.0

    if task in ("tusz", "chbmit", "siena"):
        if int(gt.get("label", 0)) == 1:
            gt_ch = {c.upper().split("-")[0] for c in gt.get("seizing_electrodes", [])}
            pred_ch = parsed.get("channels", set())
            any_ch_hit = 1.0 if (gt_ch & (pred_ch | think_ch)) else (0.5 if not gt_ch else 0.0)
            j_ans = len(gt_ch & pred_ch) / len(gt_ch | pred_ch) if (gt_ch and pred_ch) else 0.0
            if gt_ch and think_ch:
                p = len(think_ch & gt_ch) / len(think_ch)
                r = len(think_ch & gt_ch) / len(gt_ch)
                f1_th = 2 * p * r / (p + r) if (p + r) else 0.0
            else:
                f1_th = 0.0
            type_hit = 1.0 if (gt.get("seizure_type") and parsed.get("type") == gt.get("seizure_type")) else 0.0
            score = 0.40 * any_ch_hit + 0.25 * type_hit + 0.20 * j_ans + 0.15 * f1_th
        else:
            neg_hit = 1.0 if re.search(r"(no\b|non[- ]ictal|without|absen).{0,45}\b(seizure|ictal|epileptiform|evolving)", think) else 0.0
            spec_hit = 1.0 if re.search(r"\b(alpha|theta|delta|beta|symmetr|steady|organized)\b", think) else 0.0
            score = 0.50 * neg_hit + 0.50 * spec_hit
    elif task in ("hmc", "sleepedf"):
        stage = gt.get("label")
        stage_cues = {
            "W": r"alpha|posterior|wake|beta|muscle",
            "N1": r"theta|attenuat|drows|low[- ]amplitude",
            "N2": r"sigma|spindle|k[- ]?complex|11|12|13|14",
            "N3": r"delta|slow[- ]wave|high[- ]amplitude",
            "REM": r"mixed|theta|low[- ]amplitude|desynchron|rem",
        }
        cue_hit = 1.0 if re.search(stage_cues.get(stage, ""), think) else 0.0
        score = 0.50 * band_hit + 0.50 * cue_hit
    elif task == "tuab":
        sym_hit = 1.0 if re.search(r"symmetr|asymmetr|slowing|alpha|normal|abnormal", think) else 0.0
        score = 0.40 * band_hit + 0.30 * ch_hit + 0.30 * sym_hit
    elif task == "tuev":
        ev = str(gt.get("label", "")).lower()
        ev_cues = {
            "spsw": r"spike|sharp|slow[- ]wave|epileptiform|transient",
            "gped": r"generaliz|periodic|diffuse|bilateral|discharge",
            "pled": r"lateraliz|focal|periodic|asymmetr|hemispher",
            "eyem": r"eye|blink|frontal|fp1|fp2|ocular",
            "artf": r"artifact|muscle|emg|high[- ]frequenc|electrode|noise|beta",
            "bckg": r"background|organized|non[- ]specific|no\b.{0,30}(spike|discharge|artifact)|alpha",
        }
        cue_hit = 1.0 if re.search(ev_cues.get(ev, ""), think) else 0.0
        score = 0.35 * band_hit + 0.25 * ch_hit + 0.40 * cue_hit
    elif task == "eegmat":
        st = str(gt.get("label", "")).lower()
        st_cues = {
            "rest": r"rest|alpha|posterior|relax|baseline|organized",
            "arithmetic": r"arithmetic|workload|cognit|suppress|desynchron|frontal|theta|beta",
        }
        cue_hit = 1.0 if re.search(st_cues.get(st, ""), think) else 0.0
        score = 0.45 * band_hit + 0.55 * cue_hit
    elif task == "adftd":
        dg = str(gt.get("label", "")).lower()
        dg_cues = {
            "ad": r"alzheimer|diffuse|slowing|theta|delta|attenuat.{0,20}alpha",
            "ftd": r"frontotemporal|frontal|temporal|asymmetr|focal|slowing",
            "cn": r"normal|control|healthy|preserv.{0,20}alpha|posterior|symmetric|organized",
        }
        cue_hit = 1.0 if re.search(dg_cues.get(dg, ""), think) else 0.0
        score = 0.40 * band_hit + 0.20 * ch_hit + 0.40 * cue_hit
    else:
        score = band_hit

    return float(max(0.0, min(1.0, score)))


def compute_v3_reward(task: str, completion: str, gt: Dict, use_grounding: bool = True) -> Tuple[float, Dict]:
    """Compute strictly bounded [0, 1] verifiable outcome + grounding reward for VeriEEG v3."""
    parsed = parse_prediction_v3(task, completion)
    if not parsed["valid"]:
        return 0.0, {"outcome": "invalid", "parsed": parsed}

    correct = (parsed["pred"] == gt.get("label"))
    if not correct:
        return 0.0, {"outcome": "wrong", "parsed": parsed}

    if not use_grounding:
        return 1.0, {"outcome": "correct", "grounding": 0.0, "parsed": parsed}

    g = _grounding_score_v3(task, parsed, gt)
    reward = 0.90 + 0.10 * g
    return float(min(1.0, reward)), {"outcome": "correct", "grounding": g, "parsed": parsed}
