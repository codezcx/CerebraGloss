"""VeriEEG v4 High-Legibility Clinical Multi-View Renderer & DSP Evidence Extractor.

Exact native Qwen3.5-VL 32x32 visual patch grid: 1344 x 864 px (42 x 27 = 1,134 visual tokens, ZERO resize blur!).
Key physical upgrades over v1/v3:
  1. Adaptive low-amplitude waveform gain (vis=40 uV/div when med_std < 12 uV, explicitly labeled with raw med_std).
  2. Dual Frontal/Anterior vs. Posterior log-frequency STFT spectrograms (0.5-16 Hz expanded to ~65% vertical height)
     using within-window relative-dB baseline (eliminates v1 black-screen clipping on EEGMAT/ADFTD/SleepEDF).
  3. Dedicated Ant vs. Post 1D PSD curve (0.5-30 Hz) with alpha/sigma shading and dashed Peak Alpha Frequency (PAF).
  4. Quantitative Clinical Biomarker bar panel (F-theta, P-alpha, 2x sigma, cross-channel Sync, temporal Evol + DAR F/P).
  5. Enlarged bold typography sized to match Qwen3.5 16x16 patches, adaptive ultra-tight margins, clean column gutter.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import stft, welch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))
from dual_view import BANDS, apply_counterfactual_mask, extract_dsp_features

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.75,
})

FRONTAL_KEYS = ("FP1", "FP2", "F3", "F4", "F7", "F8", "FZ", "T3", "T4", "T7", "T8", "FPZ")
POSTERIOR_KEYS = ("P3", "P4", "PZ", "O1", "O2", "T5", "T6", "P7", "P8", "OZ")


def split_front_post(ch_names: Sequence[str]) -> Tuple[List[int], List[int]]:
    f_idx, p_idx = [], []
    for i, c in enumerate(ch_names):
        tok = str(c).upper().replace("EEG", "").strip().split("-")[0].strip()
        if tok in FRONTAL_KEYS:
            f_idx.append(i)
        elif tok in POSTERIOR_KEYS:
            p_idx.append(i)
    if not f_idx or not p_idx:
        mid = max(1, len(ch_names) // 2)
        f_idx = list(range(mid))
        p_idx = list(range(mid, len(ch_names)))
    return f_idx, p_idx


def extract_dsp_features_v4(data: np.ndarray, ch_names: Sequence[str], fs: float = 200.0) -> Dict:
    """Extract all v3 DSP features plus v4 Ant/Post regional biomarkers (PAF, DAR F/P, F-theta, P-alpha, med_std)."""
    data = np.asarray(data, dtype=np.float64)
    feats = extract_dsp_features(data, ch_names, fs=fs)
    C, T = data.shape
    nperseg = min(T, int(fs * 2))
    f_idx, p_idx = split_front_post(ch_names)

    f, pxx_all = welch(data, fs=fs, nperseg=nperseg, axis=-1)
    pxx_front = np.mean(pxx_all[f_idx], axis=0)
    pxx_post = np.mean(pxx_all[p_idx], axis=0)

    m_paf = (f >= 5.5) & (f <= 13.0)
    paf_hz = float(f[m_paf][np.argmax(pxx_post[m_paf])]) if np.any(m_paf) else 9.0

    def _bp(pxx, lo, hi):
        m = (f >= lo) & (f <= hi)
        return float(np.trapezoid(pxx[m], f[m])) if np.any(m) else 0.0

    tot_f = _bp(pxx_front, 0.5, 45.0) + 1e-12
    tot_p = _bp(pxx_post, 0.5, 45.0) + 1e-12
    f_theta = _bp(pxx_front, 4.0, 8.0) / tot_f
    p_alpha = _bp(pxx_post, 8.0, 13.0) / tot_p
    dar_front = _bp(pxx_front, 0.5, 4.0) / (_bp(pxx_front, 8.0, 13.0) + 1e-12)
    dar_post = _bp(pxx_post, 0.5, 4.0) / (_bp(pxx_post, 8.0, 13.0) + 1e-12)
    sigma_rel = _bp(np.mean(pxx_all, axis=0), 11.0, 16.0) / (_bp(np.mean(pxx_all, axis=0), 0.5, 45.0) + 1e-12)
    med_std = float(np.median(np.std(data, axis=1)))

    feats.update({
        "paf_hz": round(paf_hz, 1),
        "front_theta": round(f_theta, 3),
        "post_alpha": round(p_alpha, 3),
        "dar_front": round(min(99.9, dar_front), 1),
        "dar_post": round(min(99.9, dar_post), 1),
        "sigma_rel": round(sigma_rel, 3),
        "med_std_uv": round(med_std, 1),
        "_f_idx": f_idx,
        "_p_idx": p_idx,
        "_f_w": f,
        "_pxx_front": pxx_front,
        "_pxx_post": pxx_post,
    })
    return feats


def format_dsp_caption_v4(feats: Dict, ch_names: Sequence[str]) -> str:
    """Deterministic clinical visual caption grounded in ALL v4 visual sub-panels (waveform, STFTs, PSD, biomarkers)."""
    C = feats["n_ch"]
    mb = feats["mean_bands"]
    asym = feats["hemispheric_asym"]
    if asym > 0.20:
        asym_str = "left-hemisphere predominant"
    elif asym < -0.20:
        asym_str = "right-hemisphere predominant"
    else:
        asym_str = "broadly symmetric across hemispheres"

    evol = feats["evolution_ratio"]
    evol_str = "pronounced temporal amplitude evolution" if evol >= 1.6 else "steady temporal amplitude"
    sync = feats["mean_sync"]
    sync_str = "high cross-channel synchrony" if sync >= 0.45 else ("moderate synchrony" if sync >= 0.25 else "low cross-channel synchrony")
    top_ch = ", ".join(feats["top_energy_channels"][:4]) if feats["top_energy_channels"] else "none"

    paf = feats["paf_hz"]
    paf_str = "preserved posterior alpha peak" if paf >= 8.5 else "slowed posterior peak frequency"
    grad_str = (
        "stronger frontal than posterior slowing"
        if feats["dar_front"] > feats["dar_post"] * 1.35
        else ("stronger posterior slowing" if feats["dar_post"] > feats["dar_front"] * 1.35 else "comparable anterior-posterior slowing")
    )
    return (
        f"This {feats['dur_s']:.0f}-second, {C}-channel scalp EEG (median amplitude std {feats['med_std_uv']:.1f} uV) "
        f"shows a {feats['dominant_band']}-dominant spectrum (delta {mb['delta']:.2f}, theta {mb['theta']:.2f}, "
        f"alpha {mb['alpha']:.2f}, sigma {mb['sigma']:.2f}, beta {mb['beta']:.2f}) with {asym_str} power. "
        f"Anterior vs posterior PSD reveals a {paf_str} at {paf:.1f} Hz (frontal theta {feats['front_theta']:.2f}, "
        f"posterior alpha {feats['post_alpha']:.2f}, DAR F/P {feats['dar_front']:.1f}/{feats['dar_post']:.1f}, {grad_str}). "
        f"Peak waveform activity localizes to {top_ch} with {sync_str} ({sync:.2f}) and {evol_str}."
    )


def render_dual_view_v4(
    data: np.ndarray,
    ch_names: Sequence[str],
    out_png: str,
    fs: float = 200.0,
    scale_uv: float = 100.0,
    feats: Optional[Dict] = None,
) -> Dict:
    """Render high-legibility 1344 x 864 px (exact 42x27 Qwen3.5 32px grid) Clinical Multi-View Panel."""
    data = np.asarray(data, dtype=np.float64)
    C, T = data.shape
    dur_s = T / fs
    if feats is None or "_f_idx" not in feats:
        feats = extract_dsp_features_v4(data, ch_names, fs=fs)
    f_idx, p_idx = feats["_f_idx"], feats["_p_idx"]

    max_lbl = max(len(str(c)) for c in ch_names)
    left_margin = 0.068 if max_lbl >= 6 else (0.056 if max_lbl >= 4 else 0.044)

    fig = plt.figure(figsize=(8.4, 5.4), dpi=160, facecolor="white")
    gs = gridspec.GridSpec(
        3, 2,
        width_ratios=[4.15, 1.58],
        height_ratios=[3.10, 1.22, 1.22],
        wspace=0.115,
        hspace=0.255,
        left=left_margin,
        right=0.990,
        top=0.962,
        bottom=0.062,
    )

    # ---- 1. Top-Left: Multi-Channel Waveform ----
    ax_wave = fig.add_subplot(gs[0, 0])
    t = np.arange(T) / fs
    step = 2.55
    offsets = np.arange(C - 1, -1, -1) * step
    med_std = float(feats["med_std_uv"])
    vis_scale = min(float(scale_uv), 40.0) if med_std < 12.0 else float(scale_uv)
    lw = 0.50 if dur_s >= 20.0 else 0.58
    for i in range(C):
        s = data[i]
        if np.std(s) < 1e-6:
            ax_wave.plot(t, np.full_like(t, offsets[i]), color="#cbd5e0", lw=0.45)
        else:
            s_clip = np.clip(s, -4.8 * vis_scale, 4.8 * vis_scale)
            ax_wave.plot(t, -s_clip / vis_scale * 1.18 + offsets[i], color="#0f172a", lw=lw, antialiased=True)
    ax_wave.set_yticks(offsets)
    ch_fs = 7.2 if C > 8 else 8.8
    ax_wave.set_yticklabels([str(c) for c in ch_names], fontsize=ch_fs, fontweight="bold", color="#0f172a")
    ax_wave.set_xlim(0, dur_s)
    ax_wave.set_ylim(-step * 0.65, (C - 1) * step + step * 0.65)
    ax_wave.grid(axis="x", color="#cbd5e1", lw=0.55, ls="--")
    ax_wave.tick_params(axis="x", labelbottom=False, length=2.5, pad=1)
    ax_wave.tick_params(axis="y", length=2.5, pad=2)
    ax_wave.set_title(
        f"Scalp EEG ({C} ch, {dur_s:.0f}s | gain={int(vis_scale)} µV/div, std={med_std:.1f} µV)",
        fontsize=8.4, fontweight="bold", color="#0f172a", pad=3.5, loc="left",
    )

    # ---- 2. Top-Right: Per-Channel Relative Band Power Heatmap ----
    ax_bp = fig.add_subplot(gs[0, 1])
    bmat = np.sqrt(np.clip(feats["band_matrix"], 0.0, 1.0))
    ax_bp.imshow(bmat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=0.88, interpolation="nearest")
    ax_bp.set_xticks(range(len(BANDS)))
    ax_bp.set_xticklabels(["δ", "θ", "α", "σ", "β", "HF"], fontsize=8.2, fontweight="bold", color="#0f172a")
    ax_bp.set_yticks(range(C))
    ax_bp.set_yticklabels([])
    ax_bp.set_yticks(np.arange(-0.5, C, 1), minor=True)
    ax_bp.grid(which="minor", color="white", lw=0.45)
    ax_bp.tick_params(which="minor", length=0)
    ax_bp.tick_params(axis="x", length=2.5, pad=2)
    ax_bp.tick_params(axis="y", length=0)
    ax_bp.set_title("Per-Ch Power (√rel)", fontsize=8.3, fontweight="bold", color="#0f172a", pad=3.5)

    # ---- 3 & 4. Middle-Left & Bottom-Left: Regional Log-Freq Relative-dB STFT ----
    nperseg = min(T, int(fs * (2.0 if dur_s >= 15.0 else 1.5)))
    noverlap = int(nperseg * 0.80)
    f_stft, t_stft, Zxx_all = stft(data, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=-1)
    f_mask = (f_stft >= 0.5) & (f_stft <= 35.0)
    f_sel = f_stft[f_mask]

    def _warp(freq):
        return np.log2(freq + 1.5)

    y_warp = _warp(f_sel)
    y_ticks_hz = [1, 4, 8, 16, 35]
    y_ticks_pos = [_warp(h) for h in y_ticks_hz]

    db_f = 10.0 * np.log10(np.mean(np.abs(Zxx_all[f_idx]) ** 2, axis=0)[f_mask] + 1e-6)
    db_p = 10.0 * np.log10(np.mean(np.abs(Zxx_all[p_idx]) ** 2, axis=0)[f_mask] + 1e-6)
    ref_db = float(np.percentile(np.concatenate([db_f.ravel(), db_p.ravel()]), 50))
    rel_f, rel_p = db_f - ref_db, db_p - ref_db

    def _draw_spec(ax, mat, title, show_xlabel=False):
        ax.pcolormesh(t_stft, y_warp, mat, shading="gouraud", cmap="turbo", vmin=-12.0, vmax=18.0)
        for fh in [4.0, 8.0, 11.0, 16.0]:
            ax.axhline(_warp(fh), color="white", lw=0.65, ls=":", alpha=0.90)
        for mid_f, b_lbl in [(2.0, "δ"), (5.8, "θ"), (9.4, "α"), (13.3, "σ"), (24.0, "β")]:
            ax.text(
                dur_s * 0.992, _warp(mid_f), b_lbl,
                color="white", fontsize=7.0, fontweight="bold", ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#000000", alpha=0.42, edgecolor="none"),
            )
        ax.set_yticks(y_ticks_pos)
        ax.set_yticklabels([f"{h}" for h in y_ticks_hz], fontsize=7.6, fontweight="bold", color="#0f172a")
        ax.tick_params(axis="y", length=2.8, pad=2)
        ax.tick_params(axis="x", labelsize=8.0, length=2.8, pad=2, labelbottom=show_xlabel)
        for lab in ax.get_xticklabels():
            lab.set_fontweight("bold")
            lab.set_color("#0f172a")
        if show_xlabel:
            ax.set_xlabel("Time (s)", fontsize=8.3, fontweight="bold", labelpad=2, color="#0f172a")
        ax.set_title(title, fontsize=8.0, fontweight="bold", color="#0f172a", pad=3, loc="left")

    lbl_f = "Frontal / Anterior STFT" if C > 2 else f"Ch1 ({ch_names[f_idx[0]]}) STFT"
    lbl_p = "Posterior STFT" if C > 2 else f"Ch2 ({ch_names[p_idx[0]]}) STFT"
    ax_sf = fig.add_subplot(gs[1, 0], sharex=ax_wave)
    _draw_spec(ax_sf, rel_f, f"{lbl_f} (Hz, rel dB | ref={ref_db:.1f} dB)", show_xlabel=False)
    ax_sp = fig.add_subplot(gs[2, 0], sharex=ax_wave)
    _draw_spec(ax_sp, rel_p, f"{lbl_p} (Hz, rel dB)", show_xlabel=True)

    # ---- 5. Middle-Right: Ant vs Post 1D PSD Curve ----
    ax_psd = fig.add_subplot(gs[1, 1])
    f_w = feats["_f_w"]
    mw = (f_w >= 0.5) & (f_w <= 30.0)
    pf_w = 10.0 * np.log10(feats["_pxx_front"][mw] + 1e-6)
    pp_w = 10.0 * np.log10(feats["_pxx_post"][mw] + 1e-6)
    ax_psd.axvspan(8, 13, color="#90cdf4", alpha=0.32, lw=0)
    ax_psd.axvspan(11, 16, color="#faf089", alpha=0.40, lw=0)
    ax_psd.plot(f_w[mw], pf_w, color="#dc2626", lw=1.25, label="Ant/Ch1")
    ax_psd.plot(f_w[mw], pp_w, color="#2563eb", lw=1.25, label="Post/Ch2")
    ax_psd.axvline(feats["paf_hz"], color="#1d4ed8", lw=0.9, ls="--")
    ax_psd.set_xlim(0.5, 30.0)
    ax_psd.set_xticks([1, 8, 13, 20, 30])
    ax_psd.locator_params(axis="y", nbins=4)
    ax_psd.tick_params(axis="both", labelsize=7.5, length=2.8, pad=2)
    for lab in ax_psd.get_xticklabels() + ax_psd.get_yticklabels():
        lab.set_fontweight("bold")
        lab.set_color("#0f172a")
    ax_psd.grid(color="#cbd5e1", lw=0.5, ls=":")
    ax_psd.legend(fontsize=6.5, loc="upper right", frameon=True, facecolor="white", framealpha=0.85,
                  edgecolor="none", borderpad=0.2, handlelength=1.2)
    ax_psd.set_title(f"PSD dB (PAF={feats['paf_hz']:.1f} Hz)", fontsize=8.0, fontweight="bold", color="#0f172a", pad=3)

    # ---- 6. Bottom-Right: Quantitative Clinical Biomarkers ----
    ax_bio = fig.add_subplot(gs[2, 1])
    labels = ["F-θ", "P-α", "2σ", "Sync", "Evol"]
    vals = [
        float(feats["front_theta"]),
        float(feats["post_alpha"]),
        min(1.0, float(feats["sigma_rel"]) * 2.0),
        float(feats["mean_sync"]),
        min(1.0, float(feats["evolution_ratio"]) / 2.5),
    ]
    colors = ["#ea580c", "#2563eb", "#ca8a04", "#7c3aed", "#16a34a"]
    bars = ax_bio.bar(labels, vals, color=colors, width=0.62, edgecolor="#0f172a", linewidth=0.45)
    for b, v in zip(bars, vals):
        ax_bio.text(b.get_x() + b.get_width() / 2.0, min(0.95, v + 0.04), f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0f172a")
    ax_bio.set_ylim(0, 1.18)
    ax_bio.set_yticks([0.0, 0.5, 1.0])
    ax_bio.tick_params(axis="both", labelsize=7.5, length=2.8, pad=2)
    for lab in ax_bio.get_xticklabels() + ax_bio.get_yticklabels():
        lab.set_fontweight("bold")
        lab.set_color("#0f172a")
    ax_bio.grid(axis="y", color="#cbd5e1", lw=0.5, ls=":")
    ax_bio.set_axisbelow(True)
    ax_bio.set_title(f"DAR {feats['dar_front']:.1f}/{feats['dar_post']:.1f} | Asym {feats['hemispheric_asym']:+.2f}",
                     fontsize=7.6, fontweight="bold", color="#0f172a", pad=3)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    # Return JSON-serializable copy
    return {k: v for k, v in feats.items() if not k.startswith("_") and k != "band_matrix"}
