"""Clean Unified Clinical Prompts for VeriEEG v4 (High-Legibility Regional Multi-View EEG Panel)."""
from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

from prompts_v3 import UNIFIED_PROTOCOL


def build_prompt_v4(task: str, n_ch: int, dur_s: float = 10.0, view: str = "dual",
                    use_protocol: bool = True) -> str:
    """Build a unified clinical EEG prompt grounded in the v4 6-panel axis-aligned layout."""
    view_desc = (
        f"This image shows a {dur_s:.0f}-second, {n_ch}-channel clinical scalp EEG multi-view panel "
        f"(top-left: calibrated waveform trace with microvolt scale & std; top-right: per-channel relative band power; "
        f"middle/bottom-left: anterior and posterior log-frequency relative-dB spectrograms; "
        f"middle-right: anterior vs posterior PSD with peak alpha frequency PAF; "
        f"bottom-right: frontal theta, posterior alpha, sigma, synchrony, evolution, and DAR F/P biomarkers)."
    )
    proto = f" {UNIFIED_PROTOCOL}" if use_protocol else ""

    if task == "tusz":
        fmt = (
            "Determine whether an electrographic seizure is present, and if so its type "
            "(fnsz, gnsz, cpsz, absz, or tcsz) and involved electrodes. "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>seizure: yes; type: <type>; channels: <CH1,CH2,...></answer> or "
            "<answer>seizure: no; type: bckg; channels: none</answer>."
        )
    elif task in ("chbmit", "siena"):
        fmt = (
            "Determine whether an electrographic seizure is present in this scalp EEG segment. "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>seizure: yes; channels: <CH1,CH2,...></answer> or "
            "<answer>seizure: no; channels: none</answer>."
        )
    elif task in ("hmc", "sleepedf"):
        fmt = (
            "Determine the sleep stage from the visible EEG (W, N1, N2, N3, or REM). "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>stage: <W|N1|N2|N3|REM></answer>."
        )
    elif task == "tuab":
        fmt = (
            "Determine whether this routine clinical scalp EEG segment is normal or abnormal. "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>status: <normal|abnormal></answer>."
        )
    elif task == "tuev":
        fmt = (
            "Classify the primary electrographic event in this scalp EEG segment into one of six clinical categories: "
            "spsw (spike and slow wave), gped (generalized periodic epileptiform discharge), "
            "pled (periodic lateralized epileptiform discharge), eyem (eye movement artifact), "
            "artf (muscle/electrode artifact), or bckg (background). "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>event: <spsw|gped|pled|eyem|artf|bckg></answer>."
        )
    elif task == "eegmat":
        fmt = (
            "Determine whether this scalp EEG segment reflects eyes-closed resting baseline (rest) "
            "or active mental arithmetic cognitive workload (arithmetic). "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>state: <rest|arithmetic></answer>."
        )
    elif task == "adftd":
        fmt = (
            "Determine the clinical diagnostic group from this resting-state scalp EEG segment: "
            "ad (Alzheimer's disease), ftd (frontotemporal dementia), or cn (cognitively normal control). "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>diagnosis: <ad|ftd|cn></answer>."
        )
    elif task == "caption":
        return (
            f"{view_desc} Describe the visible amplitude scale, dominant background bands, anterior-vs-posterior PSD "
            "and PAF, hemispheric symmetry, peak electrodes, synchrony, and temporal evolution concisely."
        )
    else:
        raise ValueError(f"Unknown task: {task}")

    return f"{view_desc} {fmt}{proto}"
