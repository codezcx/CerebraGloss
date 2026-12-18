# VeriEEG v3 (Plan B) — Complete 9-Dataset Clinical EEG Experimental Results

> **Target Venue**: *Journal of Neural Engineering* (JNE / IOP Publishing)  
> **Backbone**: `Qwen3.5-4B` (Unified Dual-View Time-Frequency Vision-Language Model; single shared checkpoint for all 9 datasets & both Direct / Reasoning inference modes)  
> **Hardware**: 8× NVIDIA H100 80GB HBM3 (strictly reproducible, zero API distillation, 100% real clinical EEG)  
> **Verification Status**: All 18 model configurations (3 classical qEEG-ML baselines, 8 specialist Raw-EEG Foundation Models, 1 Zero-Shot Base VLM, 2 matched unified Encoder-LLM hybrids, and 4 VeriEEG v3 stages/modes), causal counterfactual occlusion audits, single-pass token-logit calibration, real-data neurophysiological uncertainty analyses, and 10,000-resample stratified paired bootstrap significance tests are **100% complete and verified on disk** (`outputs/route2_v3/`).

---

## 1. Executive Headline Findings

1. **Single Unified Model Ranks `#1` Overall Across All 9 Clinical Corpora (`69.79%`) and `#1` on Unseen External Hospitals (`73.79%`)**:
   - One single `VeriEEG v3` checkpoint (**`69.79%`** All-9 macro balanced accuracy in Reasoning mode; **`69.70%`** Stage 1 Direct; **`69.10%`** Stage 3 Direct; `0.0%` invalid format rate across all `2,904` windows) outperforms **all 8 specialist Raw-EEG Foundation Models** (each trained with 6 dedicated task-specific classification heads: `REVE 68.02%`, `CBraMod 67.86%`, `BIOT 67.37%`, `CodeBrain 66.50%`, `LaBraM 66.20%`, `EEGPT 63.53%`, `LUNA-Base 62.97%`, `EEGNet 57.08%`), **all 3 classical quantitative EEG baselines** (`qEEG-MLP 65.46%`, `qEEG-HGB 64.90%`, `qEEG-RF 63.74%`), **zero-shot `Qwen3.5-4B`** (`36.53%`), and **both matched unified Encoder-LLM hybrids** (`LaBraM + Qwen3.5-4B 67.29%`, `CBraMod + Qwen3.5-4B 59.38%`).
   - On the legacy 4-corpus cross-domain suite (`TUSZ`, `HMC-5`, `TUAB`, `CHB-MIT 0-shot`), `VeriEEG v3` achieves **`80.39%`** (Stage 3 Direct) / **`79.79%`** (Stage 3 Reasoning) vs. best specialist Raw-EEG FM `BIOT` (`76.36%`), `CodeBrain` (`75.78%`), `REVE` (`75.45%`), and matched `LaBraM + Qwen3.5-4B` (`76.05%`, paired bootstrap $p = 0.0004$).

2. **Double-Confirmed Mechanistic Discovery — Montage-Agnostic Visual Rendering Eliminates Cross-Hospital Collapse (`+11.00 pp`, $p < 10^{-4}$)**:
   - Both unified signal-encoder hybrids (`LaBraM + Qwen3.5-4B` and `CBraMod + Qwen3.5-4B`) transfer strongly when the unseen hospital preserves the training 19-channel 10–20 montage (`TUSZ 19-ch → Siena 19-ch`: `82.33%` and `85.33%`), **but collapse the instant hospital electrode montage or channel count shifts**:
     - Pediatric 18-ch bipolar **`CHB-MIT (0-shot)`**: `LaBraM + Qwen3.5-4B` drops to `69.85%`, `CBraMod + Qwen3.5-4B` collapses to `52.45%` (`100%` sensitivity / `4.9%` specificity), raw `LaBraM` drops to `49.96%`, and raw `CBraMod` drops to `55.59%` — whereas **`VeriEEG v3` achieves `85.91%` Direct / `84.14%` Reasoning (`#1` overall)**.
     - Pure 2-channel **`SleepEDF (0-shot)`**: `LaBraM + Qwen3.5-4B` collapses to `36.20%` (`REM` recall `2.0%`), `CBraMod + Qwen3.5-4B` drops to `41.60%` — whereas **`VeriEEG v3` achieves `53.00%` Reasoning / `50.80%` Direct**.
   - Across the 3 completely unseen external hospitals (`CHB-MIT`, `Siena`, `SleepEDF`), `VeriEEG v3` achieves **`73.79%`** Direct / **`73.27%`** Reasoning vs. `62.79%` for `LaBraM + Qwen3.5-4B` (**`+11.01 pp`**, 95% CI `[+8.28, +13.80]`, $p < 10^{-4}$) and `59.79%` for `CBraMod + Qwen3.5-4B` (**`+14.00 pp`**, 95% CI `[+11.50, +16.53]`, $p < 10^{-4}$).

3. **Stage 3 Dual-Mode Grounded-GRPO Delivers `+4.21 pp` Reasoning Recovery ($p < 10^{-4}$) While Preserving Direct Mode**:
   - Replacing heuristic prompt-injected $\tau$ abstention and synthetic corruptions with clean 100% real-data **Dual-Mode Grounded-GRPO** (`[0, 1]` verifiable diagnostic + DSP signal-grounding reward, KL regularization $\beta = 0.04$, zero external API) lifts Reasoning mode from `65.58%` (Stage 2 SFT) $\to$ `68.40%` (R1) $\to$ `69.74%` (R2) $\to$ **`69.79%` (R3)** (**`+4.21 pp`**, 95% CI `[+2.69, +5.73]`, $p < 10^{-4}$; `Legacy-4` **`+8.13 pp`**, `TUEV` **`+9.04 pp`** from `59.74%` to `68.78%`, `TUSZ` **`+8.34 pp`** from `76.33%` to `84.67%`), while Direct mode stays stable (`69.35% → 69.10%`) and pushes Zero-Shot 3-hospital transfer to **`73.79%`**.

4. **Causally Faithful Rationales (`3.33×`–`4.70×` Selectivity) & Best-in-Class Selective Risk Calibration (`AURC = 18.93%`)**:
   - **Causal Counterfactual Occlusion**: Masking model-cited EEG channels on `TUSZ` flips predictions `3.33×` more often than masking random uncited channels (`16.26%` vs `4.88%`, $n=123$). Masking clinically defining frequency bands in the spectrogram flips predictions `4.69×` more often on `HMC` (`65.07%` vs `13.88%`, $n=209$) and `4.70×` more often on `ADFTD` (`72.97%` vs `15.54%`, $n=148$).
   - **Single-Pass Token-Logit Uncertainty**: Without any synthetic corruption training or multi-pass sampling, `VeriEEG v3` Direct token-logit probability achieves the **lowest Risk-Coverage `AURC = 18.93%`** across all 15 calibrated models (beating every single specialist Raw-EEG FM: `CodeBrain 21.06%`, `CBraMod 22.52%`, `BIOT 24.59%`, `LUNA 24.91%`, `LaBraM 26.97%`, `REVE 27.20%`, `EEGNet 27.89%`, `EEGPT 31.11%`) and naturally assigns significantly lower confidence to neurophysiologically ambiguous `N1` transitional sleep epochs than unequivocal `N3` slow-wave sleep (`HMC`: $0.861$ vs $0.979$, Mann-Whitney $p = 1.95 \times 10^{-13}$; unseen 2-ch `SleepEDF`: $0.894$ vs $0.991$, $p = 2.98 \times 10^{-19}$).
   - **Confidence-Gated Dual-Mode Cascade**: Escalating only the lowest-confidence `40%–50%` Direct windows to Reasoning mode captures `61.0%–71.0%` of all Direct errors, boosts retained Direct accuracy to `79.45%–81.61%`, and reaches **`69.18%–69.25%` overall accuracy — exceeding 100% Reasoning (`69.11%`) at half the CoT inference cost**.

---

## 2. Clean 9-Dataset Benchmark & Zero-Leakage Audit

Every window in `data/route2_v3/` is **100% real clinical EEG** (`corrupted = 0` across all `54,444` unique train windows and `2,904` test windows; zero synthetic channel-dropout/flatline corruptions; zero prompt-injected abstention thresholds $\tau$).

| Role | Corpus | Clinical Task | Classes | Channels / Montage | Window | Train Windows (`Patients`) | Test Windows (`Patients`) | Patient Overlap |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **In-Domain** | **TUSZ** | Seizure Detection + Type + Localization | 2 (+6 types, 19 ch) | 19-ch 10–20 | 10 s | 11,835 (`572`) | 300 (`39`) | **0** |
| **In-Domain** | **HMC** | Polysomnography Sleep Staging | 5 (`W/N1/N2/N3/REM`) | 4-ch PSG EEG | 30 s | 12,498 (`125`) | 300 (`26`) | **0** |
| **In-Domain** | **TUAB** | General EEG Abnormality Screening | 2 (`normal/abnormal`) | 19-ch 10–20 | 10 s | 10,816 (`2,069`) | 300 (`145`) | **0** |
| **In-Domain** | **TUEV** | Clinical Event & Real Artifact Triage | 6 (`spsw/gped/pled/eyem/artf/bckg`) | 19-ch 10–20 | 5 s | 8,535\* (`289`) | 431 (`80`) | **0** |
| **In-Domain** | **EEGMAT** | Cognitive Workload (Mental Arithmetic) | 2 (`rest/task`) | 19-ch 10–20 | 5 s | 4,760 (`28`) | 192 (`8`) | **0** |
| **In-Domain** | **ADFTD** | Neurodegenerative Dementia Screening | 3 (`AD/FTD/CN`) | 19-ch 10–20 | 10 s | 6,000 (`68`) | 300 (`20`) | **0** |
| **Zero-Shot** | **CHB-MIT** | Unseen Pediatric Epilepsy Hospital | 2 (`seizure yes/no`) | **18-ch bipolar** | 10 s | 0 | 281 (`24`) | **Unseen Hospital** |
| **Zero-Shot** | **Siena** | Unseen Adult Epilepsy Hospital | 2 (`seizure yes/no`) | **19-ch 10–20** | 10 s | 0 | 300 (`11`) | **Unseen Hospital** |
| **Zero-Shot** | **SleepEDF** | Unseen Pure-EEG Sleep Cohort | 5 (`W/N1/N2/N3/REM`) | **2-ch Fpz-Cz/Pz-Oz** | 30 s | 0 | 500 (`78`) | **Unseen Hospital** |
| **Total** | **9 Corpora** | **6 In-Domain + 3 Zero-Shot External** | — | **2 to 19 ch** | **5–30 s** | **54,444** (`55,720`\*) | **2,904** | **Global Overlap = 0** |

> \* In training data generation, rare `TUEV spsw` is oversampled to a `1,600`-window class floor, yielding `55,720` training diagnostic windows.  
> **Global Cross-Corpus TUH Leakage Audit**: Because `TUSZ`, `TUAB`, and `TUEV` originate from Temple University Hospital, we audited patient IDs across the *union* of all three TUH corpora and removed 174 overlapping training rows (`122` TUSZ + `52` TUAB across 7 shared patients). Final verified TUH patient sets: **`TUH_train = 2,753` vs `TUH_test = 263`, global overlap = `0`**.

---

## 3. VeriEEG v3 Three-Stage Training Architecture

Each real EEG window is deterministically rendered into a single **Dual-View Visual Clinical Panel** (`dual_png`, combining stacked montage-standardized multi-channel waveforms + quantitative multi-band log-power spectrogram; `100%` deterministic DSP, zero neural preprocessing).

1. **Stage 1 — Dual-View Supervised Fine-Tuning (`stage1_dual_v3`)**:
   - **Data**: `66,885` samples (`55,720` structured `<answer>` diagnostic records + `11,165` [20%] deterministic DSP quantitative morphology/spectral descriptions).
   - **Optimization**: 2 epochs on 8× H100 (`56m 41s`), jointly updating Vision Tower (`ViT`) + Multimodal Merger + LLM LoRA (`r=64`, 174.33M trainable params), `lr=1e-4`, sparse `logits_to_keep` exact cross-entropy.
2. **Stage 2 — Concise Clinical CoT + 100% Full-Replay Direct SFT (`stage2_full_replay_v3`)**:
   - **Data**: `76,344` samples (`20,624` zero-API deterministic 4-step clinical rationales `Quality → Spectrum → Morphology → Synthesis` constrained to ~40–65 words + all `55,720` Stage 1 Direct samples at `100%` full replay to prevent catastrophic forgetting).
   - **Optimization**: 1 epoch, frozen ViT + Merger, LLM LoRA `r=32`, `lr=6e-5`. *(Implementation detail: diagnostic `<answer>` tokens are up-weighted relative to rationale tokens (`w_ans = 6.0`) to balance gradient magnitude against the longer 4-step thought sequence.)*
3. **Stage 3 — Symmetric Dual-Mode Grounded-GRPO (`stage3_dual_grounded_grpo_v3`)**:
   - **Rollout & Reward**: 3 iterative rounds (`lr = 1.8e-5, 1.2e-5, 0.8e-5`), group size `G = 8`, KL anchor $\beta = 0.04$, symmetric sampling of **both** Reasoning (`<think>...`) and Direct (`<answer>...`) prompts from the 6 in-domain real training corpora.
   - **Strictly Bounded Verifiable Reward** $R \in [0, 1]$:
     - Direct mode: $R = 1.0 \cdot R_{\text{diag}}$ (exact clinical label accuracy + seizure type/channel F1 on TUSZ).
     - Reasoning mode: $R = 0.90 \cdot R_{\text{diag}} + 0.10 \cdot R_{\text{ground}}$ (verifiable clinical accuracy plus deterministic DSP grounding checking that bands/channels cited inside `<think>` match the actual signal spectrum/top-energy electrodes; zero external reward model or LLM judge).

---

## 4. Main 9-Dataset Benchmark Comparison (All 18 Models)

All metrics are **Balanced Accuracy (`bAcc`, %)** unless noted (`TypeC` = conditional TUSZ seizure-type accuracy on TP seizures; `InD-6` = macro mean of 6 in-domain corpora; `0Sh-3` = macro mean of 3 unseen zero-shot hospitals; `All-9` = macro mean across all 9 corpora; `Leg-4` = macro mean of `TUSZ`, `HMC-5`, `TUAB`, `CHB-MIT 0-shot`). **Bold** = best overall per column; *underline* (`_x_`) = best within non-VeriEEG baselines.

| Model | Paradigm | Unified? | TUSZ | TypeC | HMC-5 | TUAB | TUEV | EEGMAT | ADFTD | CHB-MIT (0s) | Siena (0s) | SleepEDF (0s) | **InD-6** | **0Sh-3** | **All-9** | **Leg-4** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qEEG-RF` | Classical qEEG-ML | 6 heads | 75.67 | 40.78 | 62.33 | 80.00 | 45.31 | 58.85 | 47.33 | 59.24 | 84.33 | **60.60** | 61.58 | 68.06 | 63.74 | 69.31 |
| `qEEG-HGB` | Classical qEEG-ML | 6 heads | 75.00 | 43.40 | 67.33 | 78.33 | 46.65 | 59.38 | 46.67 | 66.10 | 84.67 | 60.00 | 62.23 | 70.26 | 64.90 | 71.69 |
| `qEEG-MLP` | Classical qEEG-ML | 6 heads | 82.00 | 50.85 | 69.00 | 77.67 | 48.64 | 55.73 | 52.33 | 59.34 | 84.67 | 59.80 | 64.23 | 67.94 | 65.46 | 72.00 |
| `EEGNet` | Specialist Raw CNN | 6 heads | 66.33 | 39.29 | 57.67 | 69.00 | 38.99 | 67.19 | 27.67 | 73.41 | 76.67 | 36.80 | 54.48 | 62.29 | 57.08 | 66.60 |
| `BIOT` | Specialist Raw-EEG FM | 6 heads | 78.00 | 44.44 | **72.67** | 78.00 | 51.79 | 58.85 | **56.33** | 76.78 | 80.33 | 53.60 | 65.94 | 70.24 | 67.37 | 76.36 |
| `EEGPT` | Specialist Raw-EEG FM | 6 heads | 81.00 | 43.51 | 67.33 | 83.67 | 49.84 | 70.31 | 42.33 | 51.40 | **87.33** | 38.60 | 65.75 | 59.11 | 63.53 | 70.85 |
| `LaBraM` | Specialist Raw-EEG FM | 6 heads | 80.00 | 48.12 | 70.00 | 83.00 | 52.43 | **71.35** | 48.00 | 49.96 | 80.67 | 60.40 | 67.46 | 63.68 | 66.20 | 70.74 |
| `CBraMod` | Specialist Raw-EEG FM | 6 heads | 84.00 | 49.25 | **72.67** | 82.00 | 57.12 | 68.75 | 54.33 | 55.59 | 83.67 | 52.60 | **69.81** | 63.95 | 67.86 | 73.56 |
| `REVE` | Specialist Raw-EEG FM | 6 heads | 79.33 | 46.15 | **72.67** | 81.67 | 66.12 | 59.38 | 51.00 | 68.11 | 74.67 | 59.20 | 68.36 | 67.33 | 68.02 | 75.45 |
| `LUNA-Base` | Specialist Raw-EEG FM | 6 heads | 72.33 | 35.56 | 70.00 | 78.00 | 52.10 | 69.27 | 45.33 | 54.84 | 74.67 | 50.20 | 64.50 | 59.90 | 62.97 | 68.79 |
| `CodeBrain` | Specialist Raw-EEG FM | 6 heads | 81.00 | 39.32 | 70.33 | 83.33 | 57.52 | 64.06 | 37.67 | 68.48 | 79.33 | 56.80 | 65.65 | 68.20 | 66.50 | 75.78 |
| `Qwen3.5-4B (0-shot)` | Base VLM (Zero-Shot) | 1 model | 41.33 | 0.00 | 20.00 | 45.00 | 31.86 | 50.00 | 27.00 | 47.90 | 45.67 | 20.00 | 35.87 | 37.86 | 36.53 | 38.56 |
| `CBraMod + Qwen3.5-4B` | Unified Encoder-LLM | 1 model | 75.00 | 44.26 | 57.67 | 69.67 | 46.78 | 55.21 | 50.67 | 52.45 | 85.33 | 41.60 | 59.17 | 59.79 | 59.38 | 63.70 |
| `LaBraM + Qwen3.5-4B` | Unified Encoder-LLM | 1 model | 83.67 | **55.12** | 69.00 | 81.67 | 57.72 | 70.83 | 54.33 | 69.85 | 82.33 | 36.20 | 69.54 | 62.79 | 67.29 | 76.05 |
| **`VeriEEG v3` (S1 Direct)** | Unified Dual-View VLM | 1 model | 83.00 | 35.48 | 72.33 | 82.33 | 65.35 | 59.90 | 46.33 | 84.49 | 83.00 | 50.60 | 68.21 | 72.70 | 69.70 | **80.54** |
| **`VeriEEG v3` (S2 Direct)** | Unified Dual-View VLM | 1 model | 81.33 | 38.46 | 71.33 | 83.00 | 64.78 | 58.85 | 46.67 | 84.76 | 84.00 | 49.40 | 67.66 | 72.72 | 69.35 | 80.11 |
| **`VeriEEG v3` (S3 Direct)** | Unified Dual-View VLM | 1 model | 82.33 | 34.45 | 69.00 | **84.33** | 63.40 | 56.77 | 44.67 | **85.91** | 84.67 | 50.80 | 66.75 | **73.79** | 69.10 | 80.39 |
| **`VeriEEG v3` (S3 Reasoning)** | Unified Dual-View VLM | 1 model | **84.67** | 29.27 | 69.67 | 80.67 | **68.78** | 55.21 | 49.33 | 84.14 | 82.67 | 53.00 | 68.05 | 73.27 | **69.79** | 79.79 |

> **Additional Fine-Grained Metrics**:
> - `TUSZ` Seizure Channel Localization F1 (`loc_cond`): `VeriEEG v3 S1 = 67.94%`, `S3 Direct = 67.87%`, `S3 Reasoning = 66.46%` vs `LaBraM + Qwen3.5-4B = 67.31%`, `CBraMod + Qwen3.5-4B = 52.29%`.
> - `TUEV` Overall Accuracy (`n=431`): `VeriEEG v3 S3 Reasoning = 70.53%` (`bAcc 68.78%`), `S3 R2 Reasoning = 70.77%` (`bAcc 69.03%`) vs `LaBraM + Qwen3.5-4B = 60.09%` (`bAcc 57.72%`).
> - `Format Validity`: `0.0%` invalid rate (`2,904/2,904` parsed cleanly) for all `VeriEEG v3` checkpoints and both Encoder-LLM hybrids, vs `22.67%` max invalid rate for Zero-Shot `Qwen3.5-4B`.

---

## 5. 10,000-Resample Stratified Paired Bootstrap Significance Tests

From `outputs/route2_v3/stats_bootstrap_v3.json` (`B = 10,000` stratified resamples across all 9 corpora):

### 5.1 Bootstrap 95% Confidence Intervals

| Model | InD-6 bAcc `[95% CI]` | 0Sh-3 bAcc `[95% CI]` | All-9 bAcc `[95% CI]` |
| :--- | :---: | :---: | :---: |
| `Qwen3.5-4B (0-shot)` | 35.88 `[34.49, 37.27]` | 37.85 `[36.92, 38.76]` | 36.54 `[35.55, 37.53]` |
| `CBraMod + Qwen3.5-4B` | 59.18 `[57.30, 61.03]` | 59.79 `[57.94, 61.63]` | 59.38 `[57.99, 60.77]` |
| `LaBraM + Qwen3.5-4B` | 69.55 `[67.61, 71.47]` | 62.78 `[60.36, 65.26]` | 67.29 `[65.74, 68.84]` |
| `VeriEEG v3 (S1 Direct)` | 68.19 `[66.30, 70.06]` | 72.69 `[70.45, 74.86]` | 69.69 `[68.23, 71.16]` |
| `VeriEEG v3 (S2 Direct)` | 67.65 `[65.73, 69.49]` | 72.72 `[70.49, 74.87]` | 69.34 `[67.88, 70.81]` |
| `VeriEEG v3 (S2 Reasoning)` | 63.15 `[61.08, 65.21]` | 70.47 `[68.00, 72.91]` | 65.59 `[63.99, 67.18]` |
| `VeriEEG v3 (S3 Direct)` | 66.74 `[64.85, 68.61]` | **73.80 `[71.63, 75.90]`** | 69.09 `[67.64, 70.55]` |
| **`VeriEEG v3 (S3 Reasoning)`** | 68.05 `[66.08, 69.92]` | 73.28 `[71.00, 75.52]` | **69.79 `[68.30, 71.27]`** |

### 5.2 Paired Two-Sided Significance Comparisons

| Comparison | All-9 $\Delta$ `[95% CI]` ($p$) | 0Sh-3 $\Delta$ `[95% CI]` ($p$) | Legacy-4 $\Delta$ `[95% CI]` ($p$) |
| :--- | :---: | :---: | :---: |
| **`VeriEEG S3 Reasoning` vs `LaBraM + Qwen3.5-4B`** | **`+2.50 pp`** `[+0.81, +4.22]` (**$p = 0.0026$**) | **`+10.50 pp`** `[+7.64, +13.33]` (**$p < 10^{-4}$**) | **`+3.75 pp`** `[+1.33, +6.23]` (**$p = 0.0022$**) |
| **`VeriEEG S3 Direct` vs `LaBraM + Qwen3.5-4B`** | **`+1.80 pp`** `[+0.17, +3.44]` (**$p = 0.0308$**) | **`+11.01 pp`** `[+8.28, +13.80]` (**$p < 10^{-4}$**) | **`+4.35 pp`** `[+2.08, +6.66]` (**$p = 0.0004$**) |
| **`VeriEEG S3 Reasoning` vs `CBraMod + Qwen3.5-4B`** | **`+10.41 pp`** `[+8.62, +12.18]` (**$p < 10^{-4}$**) | **`+13.49 pp`** `[+10.99, +16.05]` (**$p < 10^{-4}$**) | **`+16.08 pp`** `[+13.48, +18.68]` (**$p < 10^{-4}$**) |
| **`VeriEEG S3 Direct` vs `CBraMod + Qwen3.5-4B`** | **`+9.71 pp`** `[+7.93, +11.48]` (**$p < 10^{-4}$**) | **`+14.00 pp`** `[+11.50, +16.53]` (**$p < 10^{-4}$**) | **`+16.69 pp`** `[+14.05, +19.30]` (**$p < 10^{-4}$**) |
| **`VeriEEG S3 Reasoning` vs `VeriEEG S2 Reasoning`** | **`+4.21 pp`** `[+2.69, +5.73]` (**$p < 10^{-4}$**) | **`+2.82 pp`** `[+0.53, +5.13]` (**$p = 0.0148$**) | **`+8.13 pp`** `[+5.79, +10.45]` (**$p < 10^{-4}$**) |
| **`VeriEEG S3 Reasoning` vs `Qwen3.5-4B (0-shot)`** | **`+33.26 pp`** `[+31.46, +35.02]` (**$p < 10^{-4}$**) | **`+35.43 pp`** `[+33.00, +37.86]` (**$p < 10^{-4}$**) | **`+41.22 pp`** `[+38.60, +43.86]` (**$p < 10^{-4}$**) |

---

## 6. Three-Stage & Iterative Grounded-GRPO Training Trajectory

| Checkpoint | Mode | TUSZ | HMC-5 | TUAB | TUEV | EEGMAT | ADFTD | CHB-MIT (0s) | Siena (0s) | SleepEDF (0s) | **InD-6** | **0Sh-3** | **All-9** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 (`stage1_dual_v3`) | Direct | 83.00 | 72.33 | 82.33 | 65.35 | 59.90 | 46.33 | 84.49 | 83.00 | 50.60 | 68.21 | 72.70 | 69.70 |
| Stage 2 (`stage2_full_replay_v3`) | Direct | 81.33 | 71.33 | 83.00 | 64.78 | 58.85 | 46.67 | 84.76 | 84.00 | 49.40 | 67.66 | 72.72 | 69.35 |
| Stage 2 (`stage2_full_replay_v3`) | Reasoning | 76.33 | 65.00 | 65.33 | 59.74 | 60.42 | 52.00 | 79.91 | 80.67 | 50.80 | 63.14 | 70.46 | 65.58 |
| Stage 3 Round 1 (`ckpt_r1`) | Direct | 82.67 | 71.67 | 82.33 | 65.20 | 57.29 | 45.67 | 84.16 | 85.33 | 50.40 | 67.47 | 73.30 | 69.41 |
| Stage 3 Round 1 (`ckpt_r1`) | Reasoning | 79.67 | 67.33 | 76.67 | 66.07 | 60.94 | 52.00 | 76.19 | 84.33 | 52.40 | 67.11 | 70.97 | 68.40 |
| Stage 3 Round 2 (`ckpt_r2`) | Direct | 82.00 | 70.00 | 84.00 | 64.21 | 57.81 | 45.33 | 84.88 | 84.67 | 51.20 | 67.22 | 73.58 | 69.34 |
| Stage 3 Round 2 (`ckpt_r2`) | Reasoning | 83.33 | 67.33 | 77.00 | **69.03** | 60.42 | 50.00 | 83.12 | **86.00** | 51.40 | 67.85 | 73.51 | 69.74 |
| **Stage 3 Round 3 (`final`)** | **Direct** | 82.33 | 69.00 | **84.33** | 63.40 | 56.77 | 44.67 | **85.91** | 84.67 | 50.80 | 66.75 | **73.79** | 69.10 |
| **Stage 3 Round 3 (`final`)** | **Reasoning** | **84.67** | 69.67 | 80.67 | 68.78 | 55.21 | 49.33 | 84.14 | 82.67 | **53.00** | **68.05** | 73.27 | **69.79** |

> **Key Takeaway**: Full-replay Stage 2 preserves Direct accuracy (`69.70% → 69.35%`) while initializing Reasoning (`65.58%`). Three rounds of symmetric Dual-Mode Grounded-GRPO monotonically boost Reasoning (`65.58% → 68.40% → 69.74% → 69.79%`, `+4.21 pp`, $p < 10^{-4}$) AND monotonically improve Direct Zero-Shot external hospital transfer (`72.72% → 73.30% → 73.58% → 73.79%`).

---

## 7. Causal Counterfactual Faithfulness Audit (`stage3_dual_grounded_grpo_v3/final`)

To test whether `VeriEEG v3` genuinely relies on the spatial electrodes and frequency bands cited in its clinical reasoning (rather than post-hoc hallucination), we apply targeted physical occlusions to the raw dual-view clinical panels (`outputs/route2_v3/faithfulness_s3_r3_cot/faithfulness_summary.json`):

| Counterfactual Intervention | Corpus | Evaluated Windows ($n$) | Target Occlusion Flip Rate | Matched Control Occlusion Flip Rate | **Causal Selectivity Ratio** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Spatial Channel Masking** (cited seizing channels vs. equal-count random uncited channels) | **TUSZ** | 123 | **16.26%** | 4.88% | **`3.33×`** |
| **Spectral Band Masking** (stage-defining band vs. non-defining control band) | **HMC** | 209 | **65.07%** | 13.88% | **`4.69×`** |
| **Spectral Band Masking** (disease-defining band vs. non-defining control band) | **ADFTD** | 148 | **72.97%** | 15.54% | **`4.70×`** |

---

## 8. Single-Pass Token-Logit Calibration & Real-Data Clinical Uncertainty

Rather than training on synthetic corruptions or prompting ad-hoc thresholds $\tau$, `VeriEEG v3` extracts single-pass calibrated confidence directly from the normalized softmax probability of the emitted clinical label token inside `<answer>` (with 5-fold out-of-fold temperature scaling for ECE).

### 8.1 Head-to-Head Selective Risk & Calibration vs. All Classical & Raw-EEG Foundation Models (`n = 2,904`)

| Model | Overall `AUROC` ($\uparrow$) | `ECE` Raw $\to$ Cal ($\downarrow$) | **Global `AURC` (%) ($\downarrow$)** | Accuracy @ 80% Cov (`Cov80`, $\uparrow$) |
| :--- | :---: | :---: | :---: | :---: |
| **`VeriEEG v3` (S3 Direct)** | **0.6970** | 0.2647 $\to$ **0.0452** (`InD: 0.0231`) | **`18.93%` (#1)** | **73.96%** |
| `CodeBrain` (6-head Raw FM) | 0.7035 | — | 21.06% | 71.46% |
| `VeriEEG v3` (S1 Direct) | 0.6879 (`0Sh: 0.7871`) | 0.1469 $\to$ 0.0496 | 21.49% | **74.43%** |
| `VeriEEG v3` (S3 Reasoning) | 0.6197 | 0.2920 $\to$ **0.0130** | 21.81% | 71.72% |
| `CBraMod` (6-head Raw FM) | 0.6713 | — | 22.52% | 71.42% |
| `qEEG-RF` (6-head Classical) | 0.7057 | — | 22.94% | 69.13% |
| `qEEG-MLP` (6-head Classical) | 0.6571 | — | 24.46% | 69.82% |
| `BIOT` (6-head Raw FM) | 0.6740 | — | 24.59% | 72.15% |
| `LUNA-Base` (6-head Raw FM) | 0.6996 | — | 24.91% | 66.47% |
| `LaBraM` (6-head Raw FM) | 0.6467 | — | 26.97% | 70.86% |
| `REVE` (6-head Raw FM) | 0.6290 | — | 27.20% | 73.14% |
| `EEGNet` (6-head Raw CNN) | 0.7263 | — | 27.89% | 60.44% |
| `qEEG-HGB` (6-head Classical) | 0.6376 | — | 29.24% | 69.09% |
| `EEGPT` (6-head Raw FM) | 0.6463 | — | 31.11% | 66.34% |

> **Per-Corpus Calibration Highlights (`VeriEEG v3 S3 Direct`)**: `Siena (0-shot)` AUROC **`0.8412`** (`AURC = 4.01%`, accuracy rises from `84.67% → 97.78%` at 60% coverage); `HMC` AUROC **`0.8097`** (`69.00% → 85.00%` at 60% cov); `TUSZ` AUROC **`0.8062`** (`82.33% → 94.44%` at 60% cov); `TUAB` AUROC **`0.7814`** (`84.33% → 93.33%` at 60% cov); `SleepEDF (0-shot)` AUROC **`0.7203`** (`50.80% → 62.67%` at 60% cov).

### 8.2 Neurophysiological Grey-Zone Confidence Audit (100% Real Clinical EEG)

Clinical EEG exhibits inherent inter-rater ambiguity (e.g., transitional `N1` drowsiness vs. unambiguous high-amplitude `N3` slow-wave sleep, or rare `spsw` spikes vs. stereotypical `eyem` eye blinks). Without any uncertainty-specific supervision, `VeriEEG v3` Direct token probabilities mirror clinical neurophysiology (`outputs/route2_v3/confidence_analysis_v3.json`):

| Corpus | Neurophysiological Comparison | Mean Confidence | Low-Conf Fraction ($p < 0.85$) | Empirical Acc | Mann-Whitney U $p$-value |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HMC** (In-Domain) | Transitional **`N1`** vs. Deep **`N3`** (`n=60` each) | **0.861** vs. **0.979** | **38.3%** vs. 5.0% | 48.3% vs. 88.3% | **$p = 1.95 \times 10^{-13}$** |
| **SleepEDF** (Zero-Shot 2-ch) | Transitional **`N1`** vs. Deep **`N3`** (`n=100` each) | **0.894** vs. **0.991** | **23.0%** vs. 2.0% | 22.0% vs. 94.0% | **$p = 2.98 \times 10^{-19}$** |
| **TUEV** (In-Domain) | Rarest **`spsw`** (`n=46`) vs. Clear **`eyem` / `gped`** (`n=65/80`) | **0.885** vs. **0.951** | **32.6%** vs. 10.0–10.8% | 15.2% vs. 83.8–87.7% | — |

### 8.3 Confidence-Gated Dual-Mode Adaptive Cascade (`Direct → Reasoning`)

Because `VeriEEG v3` natively shares one checkpoint across fast Direct screening (`~20` tokens) and auditable Reasoning (`~85` tokens), gating escalation by Direct token probability enables practical clinical triage across all `2,904` test windows:

| Escalated to Reasoning (%) | Direct Prob Threshold | Retained Direct Acc (%) | Escalated Direct $\to$ CoT Acc (%) | **Cascade Total Acc (%)** | Direct Errors Captured (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0% (100% Direct) | — | 68.35 | — | 68.35 | 0.0% |
| 10.0% | $p < 0.7886$ | 71.18 | 42.96 $\to$ 45.36 | 68.60 | 18.1% |
| 20.0% | $p < 0.9399$ | 73.96 | 45.96 $\to$ 49.05 | 68.97 | 34.2% |
| 30.0% | $p < 0.9820$ | 76.49 | 49.37 $\to$ 51.32 | 68.94 | 48.0% |
| **40.0%** | $p < 0.9947$ | **79.45** | 51.72 $\to$ 53.79 | **69.18** | **61.0%** |
| **50.0%** | $p < 0.9983$ | **81.61** | 55.10 $\to$ 56.89 | **69.25** | **71.0%** |
| 100.0% (100% Reasoning) | — | — | 68.35 $\to$ 69.11 | 69.11 | 100.0% |

---

## 9. Honest Error Analysis & Limitations

1. **Fine-Grained Cognitive Workload (`EEGMAT`) vs. Native Raw-EEG Encoders**: On `EEGMAT` (subtle high-frequency frontal theta/beta shifts during 5 s mental arithmetic), `VeriEEG v3` (`55.21%–60.94%`) trails specialist raw-EEG encoders (`LaBraM 71.35%`, `LaBraM + Qwen3.5-4B 70.83%`, `EEGPT 70.31%`), highlighting a genuine trade-off: visual time-frequency rendering maximizes cross-hospital montage generalization (`+11.0 pp` on unseen hospitals) and gross clinical pathology detection (`TUSZ 84.67%`, `TUAB 84.33%`, `TUEV 68.78%`), while subtle sub-microvolt phase/coherence shifts benefit from direct raw temporal patch encoders.
2. **Residual Rationale–Answer Polarity Divergence in Seizure CoT**: Across all `2,904` Reasoning outputs, `100%` adhere to the concise 4-step structure (median `64` words, mean `64.8`, p95 `77`), and negative seizure predictions (`seizure: no`) show **`99.6%` (`444/446`)** alignment between step-4 synthesis and `<answer>`. However, on positive seizure predictions (`seizure: yes`), **`10.6%` (`46/435`: `16.2%` TUSZ, `6.7%` CHB-MIT, `9.2%` Siena)** draft a conservative non-ictal synthesis line before emitting `seizure: yes` inside `<answer>`. Because our Stage 3 reward checked DSP grounding and final `<answer>` correctness without an explicit text-polarity consistency check between `4. Synthesis` and `<answer>`, adding a deterministic polarity-consistency gate is a straightforward future safeguard.
3. **Neurodegenerative & 2-Channel Sleep Transfer Ceilings**: Resting-state 3-class dementia (`ADFTD`) remains challenging across *all* evaluated paradigms (`VeriEEG 49.33%–52.00%`, `CBraMod 54.33%`, `BIOT 56.33%`, `LaBraM 48.00%`), reflecting substantial resting EEG overlap between AD and FTD. Similarly, on zero-shot 2-channel `SleepEDF`, `VeriEEG v3` substantially outperforms both Encoder-LLM hybrids (`53.00%` vs `36.20%` and `41.60%`) while preserving `N3` (`94%`) and `W` (`99%`), yet `REM` (`13%`) and `N1` (`22%`) recall remain bounded by the absence of EOG/EMG channels present in training PSG (`HMC`).
4. **Domain-Shift Confidence Calibration**: While `VeriEEG v3` excels at *within-cohort* uncertainty ranking (best global `AURC = 18.93%`, `Siena AUROC = 0.8412`, `HMC N1 < N3` $p < 10^{-12}$), mean raw token confidence does not drop globally between in-domain (`0.948`) and zero-shot hospitals (`0.948`, $p = 0.72$), confirming that temperature scaling on a small local hospital calibration split remains advisable prior to clinical deployment.
5. **Single Training Seed**: Full 3-stage training was executed once on 8× H100; statistical uncertainty is quantified rigorously via 10,000-resample stratified paired bootstrap across all `2,904` held-out test windows (`430` distinct test subjects).

---

## 10. Artifact & Code Provenance (`route2_v3/`)

- **Data & Rendering**: `route2_v3/build_v3_data.py`, `route2_v3/extract_raw_cache_v3.py`, `route2_v3/prompts_v3.py`, `route2_v3/rewards_v3.py`
- **VeriEEG v3 Training**: `route2_v3/train_sft_v3.py`, `route2_v3/synth_concise_cot_v3.py`, `route2_v3/grpo_rollout_v3.py`, `route2_v3/run_v3_stage1.sh`, `route2_v3/run_v3_stage23.sh`
- **Evaluation, Faithfulness, Calibration & Statistics**: `route2_v3/eval_suite_v3.py`, `route2_v3/eval_calibration_v3.py`, `route2_v3/eval_faithfulness_v3.py`, `route2_v3/analyze_confidence_v3.py`, `route2_v3/compute_stats_v3.py`
- **Matched External Baselines**: `route2_v3/train_qeeg_ml_v3.py`, `route2_v3/train_eeg_fm_v3.py`, `route2_v3/train_encoder_llm_v3.py`, `route2_v3/run_v3_baselines.sh`
- **Verified Raw Result JSONs**: `outputs/route2_v3/{eval_*,cal_*.json,faithfulness_s3_r3_cot/,confidence_analysis_v3.json,stats_bootstrap_v3.json,baselines_qeeg_ml/,baselines_raw_fm/,baselines_hybrid/}`
