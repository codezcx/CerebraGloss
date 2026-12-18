"""Clean Unified Clinical Prompts for VeriEEG v3 (9 Real EEG Benchmarks, Zero Prompt-Tau Hacks).

Covers:
  - 6 Supervised Multi-Corpus Training + Patient-Disjoint Eval Tasks:
      TUSZ   : Seizure detection + 5-class subtype + 10-20 electrode localization (19-ch, 10s)
      HMC    : 5-class AASM pure-EEG sleep staging (4-ch, 30s)
      TUAB   : Routine clinical normal vs abnormal screening (19-ch, 10s)
      TUEV   : 6-class clinical event & real hospital artifact classification (19-ch, 5s)
      EEGMAT : Cognitive mental arithmetic workload vs resting baseline (19-ch, 5s)
      ADFTD  : 3-class clinical dementia diagnosis (AD / FTD / CN, 19-ch, 10s)
  - 3 Unseen Zero-Shot External Clinical Hospital Benchmarks:
      CHB-MIT  : Pediatric epilepsy seizure detection (18-ch bipolar, 10s)
      Siena    : Adult epilepsy seizure detection (19-ch 10-20, 10s)
      SleepEDF : Cross-hospital 2-ch pure-EEG 5-class sleep staging (2-ch, 30s)
"""
from __future__ import annotations

UNIFIED_PROTOCOL = (
    "Follow the 4-step clinical EEG protocol concisely (under 70 words, qualitative visual cues only): "
    "(1) technical quality & artifacts, "
    "(2) background rhythm & spectral-spatial organization, "
    "(3) salient transients / rhythmic patterns & temporal evolution, "
    "(4) clinical synthesis."
)


def build_prompt_v3(task: str, n_ch: int, dur_s: float = 10.0, view: str = "dual",
                    use_protocol: bool = True) -> str:
    """Build a clean, unified clinical EEG prompt for any of the 9 v3 benchmarks."""
    view_desc = (
        f"This image shows a {dur_s:.0f}-second, {n_ch}-channel clinical scalp EEG (top-left: fixed-scale waveform trace; "
        f"top-right: per-channel relative band power; bottom-left: 0.5-35 Hz spectrogram; bottom-right: temporal energy)."
        if view == "dual"
        else f"This image shows a {dur_s:.0f}-second, {n_ch}-channel clinical scalp EEG waveform trace (fixed microvolt scale)."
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
            f"{view_desc} Describe the visible signal quality, dominant background frequency bands, "
            "hemispheric symmetry, highest-activity electrodes, and temporal amplitude evolution concisely."
        )
    else:
        raise ValueError(f"Unknown task: {task}")

    return f"{view_desc} {fmt}{proto}"
