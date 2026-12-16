# VeriEEG: Complete Experimental Results Summary

> **Framework**: **VeriEEG** — Unified, Pure-EEG, Box-Free, Zero-API Vision-Language Framework on `Qwen3.5-4B`  
> **Target Venue**: *Journal of Neural Engineering* (JNE / IOP Publishing)  
> **Evaluation Protocol**: Strictly patient-disjoint four-corpus held-out test suite ($n = 1{,}241$ windows; 0 shared patients between train and test), strict full-denominator overall balanced accuracy (bAcc, %) at decision threshold $\tau = 0.50$ where abstentions and malformed outputs on clean windows are counted as incorrect.  
> **Hardware**: 4× NVIDIA H100 80GB HBM3 / H200 141GB (`bfloat16`, zero external APIs).

---

## 1. Benchmark Overview

| Corpus | Clinical Task | Channels / Montage | Epoch | Pilot Train $N$ | Full Official Train $N$ (Patients) | Held-Out Test $N$ (Clean + Corrupt) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **TUSZ** | Seizure detection, 5-class subtype (`fnsz/gnsz/cpsz/absz/tcsz`), 19-ch localization | 19-ch 10–20 AvgRef | 10 s | 1,199 (304 pts) | 11,957 (579 pts) | 300 + 20 |
| **HMC** | 5-class AASM sleep staging (`W/N1/N2/N3/REM`), **100% pure scalp EEG** (no EOG/EMG) | 4-ch scalp (`F4-M1, C4-M1, O2-M1, C3-M2`) | 30 s (v2/Full) | 1,250 (125 pts) | 12,498 (125 pts) | 300 + 20 |
| **TUAB** | Routine clinical abnormality screening (`normal/abnormal`) | 19-ch 10–20 AvgRef | 10 s | 1,200 (1,041 pts) | 10,868 (2,076 pts) | 300 + 20 |
| **CHB-MIT** | **Zero-shot** unseen pediatric hospital & montage seizure transfer | 18-ch Pediatric Bipolar | 10 s | 0 (zero-shot) | 0 (zero-shot) | 281 + 0 |
| **Corrupted Controls** | Severe flatline / HF burst / saturation abstention controls | Mixed | 10–30 s | 360 | 1,200 | 60 (above) |
| **Total** | **Unified Multi-Task Pure-EEG Suite** | **4–19 ch** | **10–30 s** | **4,009** | **36,523 (2,780 pts)** | **1,241** |

---

## 2. Main Comparison vs. 23 Open-Source Baselines ($\tau = 0.50$)

All 23 external open-source baselines across 5 paradigm families and VeriEEG are evaluated on the exact same 1,241 held-out windows. Classical qEEG feature classifiers and all 8 raw-EEG encoders are trained per task on the exact 35,323 clean official training windows with 90/10 patient-disjoint validation selection and evaluated zero-shot on CHB-MIT via the TUSZ head. Both matched Encoder-LLM hybrids are trained end-to-end on the exact same 36,523 windows and `Qwen3.5-4B` backbone (LoRA $r=64$, 2 epochs). Zero-shot VLMs report format-normalized scores.

| Model | Paradigm | TUSZ bAcc | $\text{TypeAcc}_{\text{cond}}$ | LocF1 | HMC-5 | HMC-4 | TUAB bAcc | CHB-MIT (0-shot) | Mean4 bAcc | Corrupt Abst. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Classical qEEG Feature ML (64 Montage-Agnostic Features, Per-Task)* | | | | | | | | | | |
| qEEG-RF | Tabular ML | 75.67 | 39.81 | -- | 62.33 | 64.17 | 80.33 | 58.89 | 69.31 | -- |
| qEEG-HGB | Tabular ML | 74.33 | 43.69 | -- | 67.33 | 66.25 | 78.67 | 66.12 | 71.61 | -- |
| qEEG-MLP | Tabular ML | 77.33 | 49.54 | -- | 69.00 | 67.92 | 78.00 | 70.75 | 73.77 | -- |
| *Raw-EEG Classifiers & Foundation Encoders (Per-Task Fine-Tuned, 35,323 Windows)* | | | | | | | | | | |
| EEGNet (JNE 2018) | Raw CNN | 77.33 | 54.02 | -- | 71.00 | 67.08 | 81.33 | 66.39 | 74.01 | -- |
| BIOT (NeurIPS 2023) | Raw encoder | 76.00 | 46.22 | -- | 72.67 | 68.75 | 81.33 | 76.98 | 76.75 | -- |
| EEGPT (NeurIPS 2024) | Raw encoder | 82.00 | 45.76 | -- | 67.33 | 64.17 | **85.33** | 59.09 | 73.44 | -- |
| LaBraM (ICLR 2024) | Raw encoder | 82.67 | 43.24 | -- | 70.00 | 69.17 | 83.67 | 76.06 | 78.10 | -- |
| CBraMod (ICLR 2025) | Raw encoder | 80.67 | 28.57 | -- | 72.67 | 69.17 | 82.00 | 66.40 | 75.44 | -- |
| REVE (NeurIPS 2025) | Raw encoder | 78.33 | 54.95 | -- | 68.00 | 63.75 | 81.33 | 67.60 | 73.81 | -- |
| LUNA-Base (NeurIPS 2025) | Raw encoder | 76.00 | 40.87 | -- | 73.33 | 70.00 | 79.00 | 54.47 | 70.70 | -- |
| CodeBrain (ICLR 2026) | Raw encoder | 84.33 | 45.86 | -- | 70.33 | 68.33 | 83.33 | 63.25 | 75.31 | -- |
| *Zero-Shot General, Medical & Prior EEG VLMs (3B to 72B, Format-Normalized)* | | | | | | | | | | |
| Qwen3.5-4B | General VLM | 45.67 | 44.44 | 3.86 | 6.33 | 7.92 | 50.33 | 45.59 | 36.98 | 36.7 |
| Qwen2.5-VL-7B | General VLM | 52.67 | 9.52 | 14.79 | 0.00 | 0.00 | 49.33 | 59.34 | 40.34 | 33.3 |
| Qwen3-VL-8B | General VLM | 49.33 | 16.67 | 2.21 | 16.00 | 20.00 | 51.00 | 49.00 | 41.33 | 0.0 |
| Qwen3.5-9B | General VLM | 1.00 | 0.00 | 0.69 | 0.33 | 0.42 | 0.00 | 3.97 | 1.33 | 96.7 |
| Qwen3.5-27B | General VLM | 48.67 | 25.00 | 1.77 | 19.67 | 24.58 | 49.33 | 51.15 | 42.20 | 40.0 |
| Qwen3-VL-32B | General VLM | 51.00 | 35.90 | 16.53 | 19.00 | 23.75 | 38.33 | 57.16 | 41.37 | 8.3 |
| Gemma-3-27B-IT | General VLM | 55.67 | 31.25 | 50.91 | 23.00 | 28.75 | 51.00 | 54.77 | 46.11 | 0.0 |
| Qwen2.5-VL-72B | General VLM | 52.33 | 12.50 | 6.07 | 20.00 | 25.00 | 47.67 | 48.42 | 42.11 | 5.0 |
| OctoMed-7B (CVPR 2026) | Medical VLM | 50.33 | 46.67 | 8.17 | 0.00 | 0.00 | 48.67 | 48.43 | 36.86 | 36.7 |
| CerebraGloss-3B (Dual, forced)\* | EEG-VLM | 56.67 | 24.63 | 12.82 | 26.33 | 32.92 | 50.67 | 64.82 | 49.62 | 0.0 |
| CerebraGloss-3B (Wave, forced)\* | EEG-VLM | 69.67 | 21.52 | 11.39 | 31.33 | 39.16 | 49.33 | 66.42 | 54.19 | 0.0 |
| *Matched Raw-EEG Encoder + LLM Hybrids (36,523 Windows, Qwen3.5-4B, LoRA $r=64$)* | | | | | | | | | | |
| CBraMod + Qwen3.5-4B | Encoder-LLM | 66.67 | **57.78** | 40.18 | 45.67 | 57.09 | 70.33 | 55.46 | 59.53 | **100.0** |
| LaBraM + Qwen3.5-4B | Encoder-LLM | 83.67 | 49.60 | **69.05** | 73.33 | 70.00 | 84.00 | 63.55 | 76.14 | **100.0** |
| *VeriEEG (Ours, Unified Qwen3.5-4B, Box-Free, Zero-API, Full-Patient Official Corpus)* | | | | | | | | | | |
| **VeriEEG (Stage 1)** | Direct | **85.00** | 32.50 | 53.75 | 72.67 | 70.83 | 83.33 | 81.24 | **80.56** | **100.0** |
| **VeriEEG (Stage 2, Full Replay)** | Direct | 84.33 | 38.02 | 54.85 | 72.67 | 70.84 | 81.67 | 79.85 | 79.63 | **100.0** |
| **VeriEEG (Stage 3, Dual-Mode)** | Direct | 83.67 | 38.84 | 55.05 | 71.00 | 68.75 | 81.67 | **82.69** | 79.76 | **100.0** |
| **VeriEEG (Stage 3, Dual-Mode)** | Reasoning | 84.67 | 41.46 | 55.99 | **74.33** | **72.09** | 80.33 | 78.52 | 79.46 | **100.0** |

\*Under our standard abstention prompt, `CerebraGloss-3B` over-abstains on clean windows (Wave: 5.01% Mean4, 100.0% corrupted abstention; Dual: 0.91% Mean4, 100.0% corrupted abstention). Even under fair forced-choice prompts, it collapses on sleep staging (31.33%) and abnormality screening (49.33%) and occasionally hallucinates `"seizures event in the bboxes"` on box-free EEG images.

Per-class HMC-5 recall for **VeriEEG Dual-Mode Stage 3 (Reasoning)**: `W 85.00%`, `N1 46.67%`, `N2 66.67%`, `N3 90.00%`, `REM 83.33%` (Mean `74.33%`). Conditional TUSZ LocF1: `68.28%` (Reasoning) / `68.24%` (Direct).

---

## 3. Representation, CoT Design & Data-Scaling Progression

| Configuration | Mode | Train $N$ | TUSZ | LocF1 | HMC-5 | HMC-4 | TUAB | CHB-MIT | Mean4 | Corrupt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot Qwen3.5-4B (Dual v1) | Direct | 0 | 45.67 | 3.86 | 6.33 | 7.92 | 50.33 | 45.59 | 36.98 | 36.7 |
| Pilot Wave-Only Stage 1 (v1, fixed 100 µV) | Direct | 4,009 | 80.33 | 42.26 | 52.67 | 62.09 | 69.33 | 40.89 (63.48\*) | 60.80 | 100.0 |
| Pilot Dual-View Stage 1 (v1, fixed 100 µV) | Direct | 4,009 | 82.67 | 49.02 | 54.00 | 58.33 | 76.67 | 53.08 (79.10\*) | 66.61 | 100.0 |
| Pilot Dual-View Stage 1 (v2, gain quant. + 30 s HMC) | Direct | 4,009 | 81.67 | 51.61 | 63.00 | 62.92 | 80.33 | 76.12 | 75.28 | 100.0 |
| Pilot Stage 2a (Verbose float CoT, unfrozen ViT) | Reasoning | 4,009 | 81.67 | 55.95 | 51.33 | 54.58 | 74.00 | 67.62 | 68.66 | 100.0 |
| Pilot Stage 2b (Verbose float CoT, frozen ViT) | Reasoning | 4,009 | 78.67 | 52.86 | 50.33 | 53.34 | 76.00 | 74.48 | 69.87 | 100.0 |
| Pilot Stage 2 v3 (Concise CoT + 30% Direct, $w_{\text{ans}}=6$) | Direct | 4,009 | 82.00 | 52.18 | 64.33 | 62.50 | 82.00 | 76.45 | 76.19 | 100.0 |
| Pilot Stage 2 v3 (Concise CoT + 30% Direct, $w_{\text{ans}}=6$) | Reasoning | 4,009 | 79.00 | 50.48 | 61.67 | 59.17 | 72.67 | 74.67 | 72.00 | 100.0 |
| Pilot Stage 3 v3 (TCS-GRPO, 3 rounds) | Direct | 4,009 | 83.00 | 56.14 | 64.33 | 60.00 | 82.67 | 73.34 | 75.84 | 100.0 |
| Pilot Stage 3 v3 (TCS-GRPO, 3 rounds) | Reasoning | 4,009 | 84.33 | **57.96** | 64.34 | 62.92 | 80.67 | 73.34 | 75.67 | 100.0 |
| Full-Patient Official Stage 1 (100% train patients) | Direct | 36,523 | **85.00** | 53.75 | **72.67** | 70.83 | **83.33** | **81.24** | **80.56** | 100.0 |
| Full Stage 2 Partial Replay (50% of 9.9k subset) | Direct | 16,218 | 83.67 | 52.66 | 71.33 | 70.41 | 82.67 | 79.79 | 79.37 | 100.0 |
| Full Stage 2 Partial Replay (50% of 9.9k subset) | Reasoning | 16,218 | 84.33 | 54.68 | 66.67 | 69.17 | 74.67 | 71.08 | 74.19 | 100.0 |
| Full Stage 2 Full Replay (100% all 36.5k Direct + CoT) | Direct | 47,756 | 84.33 | 54.85 | **72.67** | **70.84** | 81.67 | 79.85 | 79.63 | 100.0 |
| Full Stage 2 Full Replay (100% all 36.5k Direct + CoT) | Reasoning | 47,756 | 82.67 | 55.87 | 63.00 | 62.09 | 73.67 | 78.25 | 74.40 | 96.7 |

\*Diagnostic amplitude-calibrated re-render of Pilot v1 CHB-MIT verifying fixed-scale gain clipping prior to introducing unsupervised recording-level gain quantization in v2.

---

## 4. Controlled Component, Loss-Weighting, Backbone-Scaling & Grounding Ablations

### (a) 4-Panel Dual-View Component, Compression & Auxiliary Caption Decomposition (Pilot v2, $N=4{,}009$)

| Configuration | TUSZ | $\text{TypeAcc}_{\text{cond}}$ | LocF1 | HMC-5 | HMC-4 | TUAB | CHB-MIT | Mean4 | Corrupt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave-Only v2 (Panel TL only, gain-quantized) | 81.33 | **48.74** | **53.66** | 56.00 | 57.08 | 60.67 | 73.01 | 67.75 | 100.0 |
| Wave + Band-Power Heatmap (Panels TL + TR) | 77.67 | 44.95 | 49.88 | 53.00 | 58.33 | 69.33 | 71.74 | 67.94 | 100.0 |
| Wave + Log-STFT Spectrogram (Panels TL + BL) | 79.67 | 45.54 | 49.74 | 54.67 | 58.75 | 59.00 | 73.35 | 66.67 | 100.0 |
| Dual-View Linear Band Power (no $\sqrt{\cdot}$ comp.) | 71.33 | 47.42 | 40.08 | 46.33 | 52.91 | 64.33 | 60.76 | 60.69 | 100.0 |
| Dual-View without DSP Visual Captions ($p_{\text{cap}}=0$) | 66.67 | 28.09 | 35.06 | 42.67 | 53.33 | 65.33 | 61.64 | 59.08 | 100.0 |
| **Full Dual-View v2 (All 4 panels, $\sqrt{\cdot}$, $p_{\text{cap}}=0.30$)** | **81.67** | 43.86 | 51.61 | **63.00** | **62.92** | **80.33** | **76.12** | **75.28** | 100.0 |

### (b) Stage 2 Answer-Token Loss Weight Ablation ($w_{\text{ans}} = 1.0$ vs. $6.0$, Pilot v2)

| Configuration | Mode | TUSZ | $\text{TypeAcc}_{\text{cond}}$ | LocF1 | HMC-5 | HMC-4 | TUAB | CHB-MIT | Mean4 | Corrupt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pilot Stage 2 ($w_{\text{ans}}=1.0$, uniform loss) | Direct | **83.67** | **44.53** | **56.83** | 62.00 | **63.75** | 78.33 | 74.74 | 74.69 | 100.0 |
| Pilot Stage 2 ($w_{\text{ans}}=6.0$, VeriEEG default) | Direct | 82.00 | 41.88 | 52.18 | **64.33** | 62.50 | **82.00** | **76.45** | **76.19** | 100.0 |
| Pilot Stage 2 ($w_{\text{ans}}=1.0$, uniform loss) | Reasoning | **80.33** | **47.20** | **54.71** | 52.00 | 53.33 | **75.00** | 71.53 | 69.72 | 100.0 |
| Pilot Stage 2 ($w_{\text{ans}}=6.0$, VeriEEG default) | Reasoning | 79.00 | 45.69 | 50.48 | **61.67** | **59.17** | 72.67 | **74.67** | **72.00** | 100.0 |

### (c) Backbone Parameter Scaling & Cross-Architecture Generalization (Pilot v2 Dual-View)

| Backbone | Architecture | TUSZ | $\text{TypeAcc}_{\text{cond}}$ | LocF1 | HMC-5 | HMC-4 | TUAB | CHB-MIT | Mean4 | Corrupt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-2B` | Hybrid GDN/Attn (2B) | 73.33 | **45.28** | 47.26 | 47.67 | 58.75 | 61.33 | 59.64 | 60.49 | 100.0 |
| `Qwen3-VL-4B-Instruct` | Standard Attn (4B) | 77.00 | 41.03 | 47.99 | 51.67 | 50.83 | 70.67 | 59.39 | 64.68 | 100.0 |
| **`Qwen3.5-4B` (VeriEEG)** | Hybrid GDN/Attn (4B) | **81.67** | 43.86 | **51.61** | **63.00** | 62.92 | **80.33** | **76.12** | **75.28** | 100.0 |
| `Qwen3.5-9B` | Hybrid GDN/Attn (9B) | 78.67 | 43.64 | 48.03 | 62.67 | **63.33** | 74.33 | 72.95 | 72.16 | 98.3 |

### (d) Full-Patient Scale Representation Comparison ($N=36{,}523$, Gain-Quantized, LoRA $r=64$)

| Configuration | Mode | TUSZ | $\text{TypeAcc}_{\text{cond}}$ | LocF1 | HMC-5 | HMC-4 | TUAB | CHB-MIT | Mean4 | Corrupt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Wave-Only Stage 1 (gain-quantized, 30 s HMC) | Direct | 83.33 | **40.00** | **54.82** | 72.00 | 69.58 | 83.00 | **84.34** | **80.67** | 100.0 |
| **Full Dual-View Stage 1 (VeriEEG Stage 1)** | Direct | **85.00** | 32.50 | 53.75 | **72.67** | **70.83** | **83.33** | 81.24 | 80.56 | 100.0 |

> **Honest Interpretation**: Statistically indistinguishable in aggregate Mean4 ($\Delta = -0.11$ pp, $p = 0.9198$). Dual-View wins all three in-domain corpora (`85.00 / 72.67 / 83.33%` vs. `83.33 / 72.00 / 83.00%`), provides a `+7.53 pp` sample-efficiency cushion at 4k scale, and provides the visual-spectral canvas required for band-grounded reasoning and spectral counterfactual verification, whereas unsupervised gain quantization + full-patient scaling drives much of the cross-hospital Direct-mode ceiling at 36.5k scale.

### (e) Full-Patient Scale Stage 3 Clinical Grounding Bonus Ablation ($g = 0$ vs. $g > 0$, 2 Rounds)

| Configuration | Mode | TUSZ | $\text{TypeAcc}_{\text{cond}}$ | LocF1 | HMC-5 | HMC-4 | TUAB | CHB-MIT | Mean4 | Spatial $\rho$ | Spectral $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dual-Mode S3 No-Grounding ($g = 0$) | Direct | 82.00 | 38.05 | 50.97 | **71.66** | **69.58** | **82.33** | **84.01** | **80.00** | -- | -- |
| **Dual-Mode S3 Full Grounded ($g > 0$)** | Direct | **83.67** | **38.84** | **55.05** | 71.00 | 68.75 | 81.67 | 82.69 | 79.76 | -- | -- |
| Dual-Mode S3 No-Grounding ($g = 0$) | Reasoning | **85.00** | 31.62 | 52.62 | 71.33 | 69.16 | **81.00** | **81.20** | **79.63** | $2.30\times$ | $3.96\times$ |
| **Dual-Mode S3 Full Grounded ($g > 0$)** | Reasoning | 84.67 | **41.46** | **55.99** | **74.33** | **72.09** | 80.33 | 78.52 | 79.46 | **$14.50\times$** | **$4.84\times$** |

> **Key Takeaway**: Removing $g$ preserves binary Mean4 (`79.63% vs. 79.46%`, $p=0.814$), but degrades seizure subtyping by `-9.84 pp` (`41.46% -> 31.62%`), LocF1 by `-3.37 pp`, HMC-5 by `-3.00 pp`, and collapses raw-signal spatial causal selectivity **6.3×** (`14.50× -> 2.30×`).

---

## 5. Training Paradigm & Stage 3 RL Optimization Ablation

| Paradigm / Checkpoint | Mode | TUSZ | $\text{TypeAcc}_{\text{cond}}$ | LocF1 | HMC-5 | HMC-4 | TUAB | CHB-MIT | Mean4 | Corrupt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Pilot v2 (4,009 Windows): 2-Stage Direct vs. 3-Stage Dual-Mode* | | | | | | | | | | |
| 2-Stage A: S1 Visual Align (Frozen LLM) | Direct | 83.67 | 42.86 | 53.44 | 67.67 | 63.33 | 77.00 | 69.18 | 74.38 | 100.0 |
| 2-Stage A: S2 OPSD+GRPO R1 | Direct | 83.67 | 50.39 | 51.83 | 67.67 | 64.59 | 77.33 | 71.27 | 74.98 | 100.0 |
| 2-Stage A: S2 OPSD+GRPO R2 | Direct | 84.33 | **57.48** | 64.66 | 66.00 | 63.34 | 76.67 | 69.85 | 74.21 | 100.0 |
| 2-Stage A: S2 OPSD+GRPO R3 (Final) | Direct | 81.67 | 50.00 | **65.32** | 66.67 | 62.09 | 78.33 | 68.49 | 73.79 | 100.0 |
| 2-Stage B: Joint S1 → Direct OPSD+GRPO R1 | Direct | 83.33 | 47.93 | 54.21 | 64.67 | 67.08 | 80.33 | 73.71 | 75.51 | 100.0 |
| 2-Stage B: Joint S1 → Direct OPSD+GRPO R2 | Direct | 82.67 | 47.20 | 55.13 | 62.67 | 62.50 | 79.33 | 73.00 | 74.42 | 100.0 |
| 3-Stage Pilot v3 (TCS-GRPO Final) | Direct / Reason. | 83.00 / 84.33 | 45.16 / 46.46 | 56.14 / 57.96 | 64.33 / 64.34 | 60.00 / 62.92 | 82.67 / 80.67 | 73.34 / 73.34 | 75.84 / 75.67 | 100.0 |
| *Full-Patient Corpus: Partial-Replay S2 → CoT-Only S3 (OPSD vs. Pure TCS-GRPO)* | | | | | | | | | | |
| Partial-Replay Stage 2 (Pre-RL) | Reasoning | 84.33 | 29.27 | 54.68 | 66.67 | 69.17 | 74.67 | 71.08 | 74.19 | 100.0 |
| CoT-Only S3 OPSD Ablation R1 ($\lambda_{\text{OPSD}}=0.40$) | Reasoning | 81.00 | 27.61 | 60.03 | 67.67 | 64.16 | 73.33 | 67.11 | 72.28 | 100.0 |
| CoT-Only S3 Pure TCS-GRPO R1 ($\lambda_{\text{OPSD}}=0$) | Reasoning | 81.00 | 26.32 | 60.04 | 66.00 | 63.33 | 77.67 | 68.49 | 73.29 | 100.0 |
| CoT-Only S3 Pure TCS-GRPO R2 | Reasoning | **85.67** | 32.81 | 58.57 | 70.33 | 66.25 | 80.67 | 77.87 | 78.64 | 100.0 |
| CoT-Only S3 Pure TCS-GRPO R3 (Final) | Direct / Reason. | 83.33 / 83.33 | 35.77 / 32.52 | 55.50 / 55.68 | 70.33 / 71.33 | 69.17 / 70.00 | **82.67** / 79.00 | 80.59 / 78.56 | 79.23 / 78.06 | 100.0 |
| *Full-Patient Corpus: Full-Replay S2 → Dual-Mode Pure Symmetric TCS-GRPO (Ours)* | | | | | | | | | | |
| Full-Replay Stage 2 (Pre-RL) | Direct / Reason. | 84.33 / 82.67 | 38.02 / 30.95 | 54.85 / 55.87 | 72.67 / 63.00 | 70.84 / 62.09 | 81.67 / 73.67 | 79.85 / 78.25 | 79.63 / 74.40 | 100.0 / 96.7 |
| Dual-Mode S3 TCS-GRPO R1 | Direct / Reason. | 80.33 / 82.00 | 38.76 / 35.56 | 57.98 / 61.26 | **74.67** / 71.00 | **73.33** / 69.59 | 80.67 / 80.33 | 78.94 / 72.69 | 78.65 / 76.50 | 100.0 |
| **Dual-Mode S3 TCS-GRPO R2 (Selected)** | Direct | 83.67 | 38.84 | 55.05 | 71.00 | 68.75 | 81.67 | **82.69** | **79.76** | 100.0 |
| **Dual-Mode S3 TCS-GRPO R2 (Selected)** | Reasoning | 84.67 | 41.46 | 55.99 | 74.33 | 72.09 | 80.33 | 78.52 | 79.46 | 100.0 |
| Dual-Mode S3 TCS-GRPO R3 | Direct / Reason. | 82.33 / 83.33 | 38.71 / 36.67 | 56.03 / 55.18 | 69.67 / 72.33 | 69.17 / 72.50 | 81.33 / 79.00 | 80.28 / 80.95 | 78.40 / 78.90 | 100.0 / 98.3 |

---

## 6. Single-Pass Decision-Token Calibration & Selective Risk–Coverage ($n = 1{,}181$ Clean Windows)

| Model | Subset ($n$) | Acc (%) | AUROC ↑ | Raw ECE ↓ | Cal. ECE (5-fold OOF) ↓ | Brier ↓ | AURC (%) ↓ | E-AURC (%) ↓ | SelAcc@80% | SelAcc@60% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pilot Stage 1 (Direct, 4k) | ALL (1,181) | 75.11 | 0.7221 | 0.0510 | 0.0279 | 0.1647 | 14.58 | 11.18 | 81.27 | 86.04 |
| Full Wave-Only Stage 1 (Direct, 36.5k) | ALL (1,181) | **80.61** | **0.8153** | 0.0439 | 0.0202 | **0.1253** | **6.36** | **4.33** | **88.25** | **92.81** |
| Full Dual-View Stage 1 (Direct, 36.5k) | ALL (1,181) | 80.52 | 0.7882 | **0.0405** | 0.0204 | 0.1316 | 7.50 | 5.46 | 87.09 | 91.82 |
| CoT-Only S3 Final (Direct) | ALL (1,181) | 78.92 | 0.7904 | 0.0951 | **0.0156** | 0.1373 | 8.11 | 5.70 | 85.71 | 90.97 |
| CoT-Only S3 Final (Reasoning) | ALL (1,181) | 77.65 | 0.6731 | 0.2078 | 0.0173 | 0.1664 | 12.75 | 10.03 | 81.38 | 83.64 |
| **Dual-Mode S3 (Direct, Ours)** | ALL (1,181) | 79.68 | 0.7819 | 0.1537 | 0.0505 | 0.1390 | 7.61 | 5.38 | 84.97 | 91.11 |
| **Dual-Mode S3 (Reasoning, Ours)** | ALL (1,181) | 79.25 | 0.7305 | 0.2021 | 0.0507 | 0.1554 | 9.73 | 7.40 | 84.66 | 88.15 |
| Dual-Mode S3 (Reasoning, Ours) | **TUSZ (300)** | 84.33 | 0.7906 | 0.1552 | 0.0361 | 0.1258 | **5.49** | **4.17** | **89.58** | **95.56** |
| Dual-Mode S3 (Direct, Ours) | TUSZ / HMC / TUAB / CHB | 83.7 / 71.0 / 81.7 / 82.6 | 0.760 / 0.787 / 0.799 / 0.756 | -- | 0.037 / 0.080 / 0.046 / 0.020 | -- | 6.25 / 11.76 / 6.23 / 6.99 | 4.81 / 7.03 / 4.41 / 5.34 | -- | 92.8 / 86.1 / 93.3 / 90.5 |

Prompt-conditioned 5-$\tau$ sweep ($\tau \in \{0.50, 0.55, 0.65, 0.75, 0.85\}$) on Dual-Mode S3 Reasoning achieves **100.0% sample-level monotonicity** and **100.0% corrupted-control recall**.

---

## 7. Raw-Signal Counterfactual Faithfulness Audit

### (a) Cross-Paradigm Aggregate Causal Selectivity

| Model / Paradigm | TUSZ $n$ | Cited $\Delta_{\text{flip}}$ | Random $\Delta_{\text{flip}}$ | Spatial $\rho_{\text{causal}}$ | HMC $n$ | Defining $\Delta_{\text{flip}}$ | Control $\Delta_{\text{flip}}$ | Spectral $\rho_{\text{causal}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pilot Stage 3 v3 (Reasoning) | 127 | 29.92% | 7.87% | $3.80\times$ | 193 | 75.13% | 16.06% | $4.68\times$ |
| 2-Stage A (Direct OPSD+GRPO) | 132 | 24.24% | 3.79% | $6.40\times$ | 200 | 38.00% | 9.50% | $4.00\times$ |
| 2-Stage B (Direct OPSD+GRPO) | 125 | 22.40% | 4.80% | $4.67\times$ | 188 | 69.68% | 20.21% | $3.45\times$ |
| CoT-Only S3 Final (Reasoning) | 123 | 17.07% | 4.88% | $3.50\times$ | 214 | 48.60% | 15.89% | $3.06\times$ |
| Dual-Mode S3 No-Grounding ($g = 0$) | 117 | 19.66% | 8.55% | $2.30\times$ | 214 | 51.87% | 13.08% | $3.96\times$ |
| **Dual-Mode S3 (Reasoning, Ours, $g > 0$)** | **122** | **23.77%** | **1.64%** | **$14.50\times$** | **221** | **54.75%** | **11.31%** | **$4.84\times$** |

### (b) Per-Stage HMC Spectral Band-Notch Breakdown (Dual-Mode S3 Reasoning vs. Pilot S3 v3)

| Sleep Stage (Defining Band vs. 22–30 Hz Control) | $n_{\text{Full}}$ | Def. $\Delta_{\text{flip}}$ | Ctrl. $\Delta_{\text{flip}}$ | $\rho_{\text{causal}}$ (Full) | $\rho_{\text{causal}}$ (Pilot) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| W (Wake; $\alpha$: 8–13 Hz) | 51 | 29.41% | 7.84% | $3.75\times$ | $7.00\times$ |
| N1 ($\theta$: 4–8 Hz) | 27 | 74.07% | 22.22% | $3.33\times$ | $2.33\times$ |
| N2 ($\sigma$ spindles: 11–16 Hz) | 39 | 71.79% | 15.38% | $4.67\times$ | $9.25\times$ |
| **N3 (Slow-wave $\delta$: 0.5–4 Hz)** | **54** | **100.00%** | **0.00%** | **$\infty$** | **$\infty$** |
| REM ($\theta$: 4–8 Hz, pure EEG without EOG/EMG) | 50 | 8.00% | 18.00% | $0.44\times$ | $1.86\times$ |

---

## 8. Statistical Significance (10,000-Resample Paired Bootstrap on Aligned $n=1{,}241$ Test Set)

### 95% Bootstrap Confidence Intervals (Mean4 bAcc, %)

- **VeriEEG Full Stage 1 (Direct)**: `80.56%` `[78.31%, 82.72%]`
- **VeriEEG Dual-Mode Stage 3 (Direct)**: `79.76%` `[77.49%, 81.94%]`
- **VeriEEG Dual-Mode Stage 3 (Reasoning)**: `79.46%` `[77.23%, 81.65%]`
- **Full Wave-Only Stage 1 (Direct)**: `80.67%` `[78.43%, 82.85%]`
- **LaBraM + Qwen3.5-4B (Best Hybrid)**: `76.14%` `[73.98%, 78.25%]`
- **CBraMod + Qwen3.5-4B**: `59.53%` `[57.31%, 61.75%]`
- **CerebraGloss-3B (Wave, forced-choice)**: `54.19%` `[51.85%, 56.53%]`
- **Gemma-3-27B-IT**: `46.11%` `[43.74%, 48.49%]`
- **Qwen2.5-VL-72B**: `42.10%` `[40.67%, 43.51%]`
- **OctoMed-7B**: `36.86%` `[35.04%, 38.75%]`

### Paired Two-Sided Bootstrap Comparisons ($\Delta$ Mean4 bAcc)

| Comparison | $\Delta$ Mean4 (pp) | 95% CI (pp) | Two-Sided $p$-Value |
| :--- | :---: | :---: | :---: |
| VeriEEG Stage 1 Direct vs. `LaBraM + Qwen3.5-4B` | **+4.42** | `[+2.31, +6.46]` | **$< 10^{-4}$** |
| VeriEEG Dual S3 Direct vs. `LaBraM + Qwen3.5-4B` | **+3.62** | `[+1.45, +5.77]` | **0.0012** |
| VeriEEG Dual S3 Reasoning vs. `LaBraM + Qwen3.5-4B` | **+3.33** | `[+1.14, +5.46]` | **0.0030** |
| VeriEEG Stage 1 Direct vs. `CBraMod + Qwen3.5-4B` | **+21.03** | `[+18.16, +23.89]` | **$< 10^{-4}$** |
| VeriEEG Stage 1 Direct vs. `CerebraGloss-3B` (Wave forced) | **+26.37** | `[+23.47, +29.26]` | **$< 10^{-4}$** |
| VeriEEG Stage 1 Direct vs. `Gemma-3-27B-IT` / `Qwen2.5-VL-72B` / `OctoMed-7B` | **+34.45 / +38.46 / +43.70** | `[>31.2]` | **$< 10^{-4}$** |
| VeriEEG Dual S3 Reasoning vs. Full-Replay S2 Reasoning | **+5.07** | `[+3.02, +7.08]` | **$< 10^{-4}$** |
| VeriEEG Dual S3 Direct vs. VeriEEG Dual S3 Reasoning | +0.29 | `[-1.16, +1.75]` | 0.6844 (n.s.) |
| VeriEEG Dual S3 Reasoning ($g>0$) vs. No-Grounding ($g=0$) | -0.17 | `[-1.73, +1.40]` | 0.8140 (n.s.) |
| VeriEEG Full Dual S1 vs. Full Wave-Only S1 | -0.11 | `[-1.77, +1.58]` | 0.9198 (n.s.) |
| Pilot Dual-View v2 vs. Pilot Wave-Only v2 | **+7.53** | `[+4.97, +10.11]` | **$< 10^{-4}$** |
| Pilot Dual-View v2 vs. Linear Band Power (no $\sqrt{\cdot}$) | **+14.59** | `[+11.58, +17.60]` | **$< 10^{-4}$** |
| Pilot Dual-View v2 vs. No DSP Captions ($p_{\text{cap}}=0$) | **+16.20** | `[+13.19, +19.25]` | **$< 10^{-4}$** |
| Full Stage 1 Direct (36.5k) vs. Pilot Dual-View v2 (4k) | **+5.28** | `[+3.17, +7.44]` | **$< 10^{-4}$** |

---

## 9. End-to-End Rendering & Inference Latency Benchmarks

| Pipeline Stage | Configuration / Corpus | Mean Latency | Median Latency | Throughput / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Dual-View CPU Render** (single core) | TUSZ (19-ch, 10 s) | 288.9 ms/win | 284.6 ms/win | Deterministic, CPU-only |
| **Dual-View CPU Render** (single core) | HMC (4-ch, 30 s) | 228.0 ms/win | 219.3 ms/win | Deterministic, CPU-only |
| **Dual-View CPU Render** (single core) | TUAB (19-ch, 10 s) | 292.6 ms/win | 282.1 ms/win | Deterministic, CPU-only |
| **Dual-View CPU Render** (single core) | CHB-MIT (18-ch, 10 s) | 291.3 ms/win | 288.7 ms/win | Deterministic, CPU-only |
| **vLLM Inference** (1× H100 80GB) | **Direct Mode** (batch-1 interactive) | **206.7 ms/win** | 191.1 ms/win | Mean 28.1 output tokens |
| **vLLM Inference** (1× H100 80GB) | **Direct Mode** (batched, $n=200$) | **23.5 ms/win** | -- | **42.57 win/s** ($>425\times$ real-time) |
| **vLLM Inference** (1× H100 80GB) | **Reasoning Mode** (batch-1 interactive) | **653.8 ms/win** | 662.2 ms/win | Mean 137.4 output tokens ($3.16\times$ Direct) |
| **vLLM Inference** (1× H100 80GB) | **Reasoning Mode** (batched, $n=200$) | **24.6 ms/win** | -- | **40.69 win/s** ($>400\times$ real-time) |

---

## 10. Verified Manuscript & Reproducibility Paths (Local Workspace)

- **JNE Manuscript PDF**: `jne_manuscript/main.pdf` (0 LaTeX errors, 0 overfull hbox, 291-word abstract $\le 300$-word IOP limit)
- **Overleaf Submission Zip**: `VeriEEG_JNE_Overleaf.zip` (25 clean `.tex/.cls/.bib/.pdf` files, 2.16 MB)
- **Main Results JSONs**: `outputs/route2_full_4b/`, `outputs/route2_full_4b_v2/`
- **External Baselines**: `outputs/baselines_qeeg_ml/`, `outputs/baselines_raw_fm/`, `outputs/baselines_vlm/`, `outputs/baselines_hybrid/`
- **Controlled Ablations, Bootstrap Stats & Latency**: `outputs/route2_ablations/`
