#!/usr/bin/env bash
set -euo pipefail

export NCCL_NVLS_ENABLE=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY_FM=/inspire/hdd/global_user/zhangchenxi-253108310322/miniconda3/envs/neuroai/bin/python
TORCHRUN_VLLM=/inspire/hdd/global_user/zhangchenxi-253108310322/EEGAgentBench/.venv_vllm/bin/torchrun

OUT_FM="outputs/route2_v3/baselines_raw_fm"
OUT_HYB="outputs/route2_v3/baselines_hybrid"
mkdir -p "$OUT_FM" "$OUT_HYB"

echo "============================================================"
echo "  PHASE 1: Launch ALL 8 Raw-EEG Foundation Models IN PARALLEL (GPUs 0..7)"
echo "============================================================"
MODELS=(eegnet biot eegpt labram cbramod reve luna codebrain)
PIDS=()
for i in "${!MODELS[@]}"; do
  M="${MODELS[$i]}"
  echo "  [GPU $i] Launching $M -> $OUT_FM/${M}.log"
  $PY_FM route2_v3/train_eeg_fm_v3.py \
    --model "$M" \
    --gpu "$i" \
    --epochs 15 \
    --batch-size 64 \
    --lr-backbone 1e-4 \
    --lr-head 5e-4 \
    --seed 42 \
    --out-dir "$OUT_FM" > "$OUT_FM/${M}.log" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "  [OK] ${MODELS[$i]} finished!"
  else
    echo "  [FAIL] ${MODELS[$i]} exited with error (check $OUT_FM/${MODELS[$i]}.log)"
    FAIL=1
  fi
done
echo "=== Phase 1 Raw-EEG FM sweep finished (fail=$FAIL) ==="

echo "============================================================"
echo "  PHASE 2: Matched Unified Encoder-LLM Hybrids on 8x H100 DDP"
echo "============================================================"
$TORCHRUN_VLLM --nproc_per_node=8 --master_port=29761 route2_v3/train_encoder_llm_v3.py \
  --encoder labram \
  --epochs 2 \
  --micro-bs 8 \
  --grad-accum 1 \
  --lr-llm 1.5e-4 \
  --lr-enc 1.0e-4 \
  --lr-proj 3.0e-4 \
  --lora-r 64 \
  --grad-ckpt 0 \
  --seed 42 \
  --out-dir "$OUT_HYB/labram_qwen35_4b_v3"

$TORCHRUN_VLLM --nproc_per_node=8 --master_port=29762 route2_v3/train_encoder_llm_v3.py \
  --encoder cbramod \
  --epochs 2 \
  --micro-bs 8 \
  --grad-accum 1 \
  --lr-llm 1.5e-4 \
  --lr-enc 1.0e-4 \
  --lr-proj 3.0e-4 \
  --lora-r 64 \
  --grad-ckpt 0 \
  --seed 42 \
  --out-dir "$OUT_HYB/cbramod_qwen35_4b_v3"

echo "=== ALL VeriEEG v3 EXTERNAL BASELINES COMPLETE ==="
