#!/usr/bin/env bash
set -euo pipefail

export NCCL_NVLS_ENABLE=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/inspire/hdd/global_user/zhangchenxi-253108310322/EEGAgentBench/.venv_vllm/bin/python
TORCHRUN=/inspire/hdd/global_user/zhangchenxi-253108310322/EEGAgentBench/.venv_vllm/bin/torchrun

V3_OUT="outputs/route2_v3"
S1_DIR="$V3_OUT/stage1_dual_v3"
TRAIN_META="data/route2_v3/train_meta.jsonl"
TEST_META="data/route2_v3/test_meta.jsonl"

mkdir -p "$V3_OUT"

echo "============================================================"
echo "  VeriEEG v3 Stage 1: Clean 6-Corpus Visual-Spectral SFT (8x H100)"
echo "============================================================"
$TORCHRUN --nproc_per_node=8 --master_port=29701 route2_v3/train_sft_v3.py \
  --base-model models/Qwen3.5-4B \
  --meta "$TRAIN_META" \
  --mode stage1 \
  --view dual \
  --epochs 2 \
  --micro-bs 4 \
  --grad-accum 2 \
  --lr 1.5e-4 \
  --lora-r 64 \
  --lora-alpha 128 \
  --include-visual 1 \
  --unfreeze-merger 1 \
  --caption-ratio 0.20 \
  --upsample-min-cls 1600 \
  --grad-ckpt 0 \
  --num-workers 8 \
  --seed 42 \
  --out-dir "$S1_DIR"

echo "============================================================"
echo "  VeriEEG v3 Stage 1 Eval (Direct + Single-Pass Calibration)"
echo "============================================================"
$PY route2_v3/eval_suite_v3.py \
  --model "$S1_DIR" \
  --meta "$TEST_META" \
  --out-dir "$V3_OUT/eval_s1_direct" \
  --view dual --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

$PY route2_v3/eval_calibration_v3.py \
  --model "$S1_DIR" \
  --meta "$TEST_META" \
  --out-json "$V3_OUT/cal_s1_direct.json" \
  --out-preds "$V3_OUT/cal_s1_direct_preds.jsonl" \
  --view dual --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

echo "=== VeriEEG v3 STAGE 1 COMPLETE -> $S1_DIR ==="
