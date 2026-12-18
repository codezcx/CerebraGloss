#!/usr/bin/env bash
set -euo pipefail

export NCCL_NVLS_ENABLE=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/inspire/hdd/global_user/zhangchenxi-253108310322/EEGAgentBench/.venv_vllm/bin/python
TORCHRUN=/inspire/hdd/global_user/zhangchenxi-253108310322/EEGAgentBench/.venv_vllm/bin/torchrun

V3_OUT="outputs/route2_v3"
S1_DIR="$V3_OUT/stage1_dual_v3"
S2_DIR="$V3_OUT/stage2_full_replay_v3"
S3_ROOT="$V3_OUT/stage3_dual_grounded_grpo_v3"
TRAIN_META="data/route2_v3/train_meta.jsonl"
TEST_META="data/route2_v3/test_meta.jsonl"
COT_JSONL="data/route2_v3/concise_cot_full_replay_v3.jsonl"

mkdir -p "$V3_OUT" "$S3_ROOT"

echo "============================================================"
echo "  VeriEEG v3 Stage 2A: Zero-API Qualitative CoT Synth + 100% Full-Replay"
echo "============================================================"
$PY route2_v3/synth_concise_cot_v3.py \
  --model models/Qwen3.5-4B \
  --meta "$TRAIN_META" \
  --out-jsonl "$COT_JSONL" \
  --cot-per-task 3600 \
  --upsample-direct-min-cls 1600 \
  --gpus 0,1,2,3,4,5,6,7 \
  --seed 42

echo "============================================================"
echo "  VeriEEG v3 Stage 2B: Full-Replay Dual-Mode CoT SFT (8x H100)"
echo "============================================================"
$TORCHRUN --nproc_per_node=8 --master_port=29711 route2_v3/train_sft_v3.py \
  --base-model "$S1_DIR" \
  --mode jsonl \
  --sft-jsonl "$COT_JSONL" \
  --view dual \
  --thinking 1 \
  --epochs 1 \
  --micro-bs 4 \
  --grad-accum 2 \
  --lr 6e-5 \
  --lora-r 32 \
  --lora-alpha 64 \
  --include-visual 0 \
  --unfreeze-merger 0 \
  --answer-weight 6.0 \
  --grad-ckpt 0 \
  --num-workers 8 \
  --seed 42 \
  --out-dir "$S2_DIR"

$PY route2_v3/eval_suite_v3.py \
  --model "$S2_DIR" \
  --meta "$TEST_META" \
  --out-dir "$V3_OUT/eval_s2_direct" \
  --view dual --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

$PY route2_v3/eval_suite_v3.py \
  --model "$S2_DIR" \
  --meta "$TEST_META" \
  --out-dir "$V3_OUT/eval_s2_cot" \
  --view dual --thinking 1 --max-tokens 224 --gpus 0,1,2,3,4,5,6,7

echo "============================================================"
echo "  VeriEEG v3 Stage 3: Dual-Mode Grounded-GRPO (3 Rounds, 8x H100)"
echo "============================================================"
LORA_CKPT="$S3_ROOT/lora_state.pt"
CUR_MODEL="$S2_DIR"
LRS=(1.8e-5 1.2e-5 0.8e-5)
ROUNDS=${#LRS[@]}

for idx in $(seq 0 $((ROUNDS - 1))); do
  R=$((idx + 1))
  LR="${LRS[$idx]}"
  echo "------------------------------------------------------------"
  echo "  Stage 3 Dual-Mode Grounded-GRPO Round $R / $ROUNDS | lr=$LR | policy=$CUR_MODEL"
  echo "------------------------------------------------------------"
  ROLL_COT="$S3_ROOT/rollouts_r${R}_cot.jsonl"
  ROLL_DIR="$S3_ROOT/rollouts_r${R}_direct.jsonl"
  ROLL_ALL="$S3_ROOT/rollouts_r${R}.jsonl"
  NEXT_MODEL="$S3_ROOT/ckpt_r${R}"

  $PY route2_v3/grpo_rollout_v3.py \
    --model "$CUR_MODEL" \
    --meta "$TRAIN_META" \
    --out-jsonl "$ROLL_COT" \
    --view dual --thinking 1 --use-grounding 1 \
    --n-tusz 320 --n-hmc 360 --n-tuab 300 --n-tuev 360 --n-eegmat 240 --n-adftd 300 \
    --group-size 8 --max-tokens 224 --temperature 0.85 \
    --gpus 0,1,2,3,4,5,6,7 --seed $((3100 + R * 47))

  $PY route2_v3/grpo_rollout_v3.py \
    --model "$CUR_MODEL" \
    --meta "$TRAIN_META" \
    --out-jsonl "$ROLL_DIR" \
    --view dual --thinking 0 --use-grounding 1 \
    --n-tusz 260 --n-hmc 300 --n-tuab 240 --n-tuev 300 --n-eegmat 200 --n-adftd 240 \
    --group-size 8 --max-tokens 96 --temperature 0.85 \
    --gpus 0,1,2,3,4,5,6,7 --seed $((3500 + R * 53))

  $PY - "$ROLL_COT" "$ROLL_DIR" "$ROLL_ALL" $((3900 + R)) <<'EOF'
import random, sys
cot_p, dir_p, out_p, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
lines = open(cot_p).readlines() + open(dir_p).readlines()
random.Random(seed).shuffle(lines)
with open(out_p, "w") as f:
    f.writelines(lines)
print(f"[merge_rollouts_v3] Merged {len(lines)} contrastive dual-mode rollouts -> {out_p}", flush=True)
EOF

  $TORCHRUN --nproc_per_node=8 --master_port=$((29730 + R)) route2/opsd_grpo_update.py \
    --ref-model "$S2_DIR" \
    --rollout-jsonl "$ROLL_ALL" \
    --lora-ckpt "$LORA_CKPT" \
    --out-merged "$NEXT_MODEL" \
    --thinking 1 \
    --max-comp-len 288 \
    --lr "$LR" \
    --beta-kl 0.04 \
    --opsd-weight 0.0 \
    --clip-eps 0.20 \
    --micro-bs 4 \
    --grad-accum 2 \
    --lora-r 32 \
    --lora-alpha 64 \
    --include-visual 0 \
    --grad-ckpt 1 \
    --seed $((3800 + R * 31))

  $PY route2_v3/eval_suite_v3.py \
    --model "$NEXT_MODEL" \
    --meta "$TEST_META" \
    --out-dir "$V3_OUT/eval_s3_r${R}_direct" \
    --view dual --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

  $PY route2_v3/eval_suite_v3.py \
    --model "$NEXT_MODEL" \
    --meta "$TEST_META" \
    --out-dir "$V3_OUT/eval_s3_r${R}_cot" \
    --view dual --thinking 1 --max-tokens 224 --gpus 0,1,2,3,4,5,6,7

  CUR_MODEL="$NEXT_MODEL"
done

ln -sfn "ckpt_r${ROUNDS}" "$S3_ROOT/final"

echo "============================================================"
echo "  VeriEEG v3 Final Calibration Suite (Direct + Reasoning)"
echo "============================================================"
$PY route2_v3/eval_calibration_v3.py \
  --model "$S3_ROOT/final" \
  --meta "$TEST_META" \
  --out-json "$V3_OUT/cal_s3_direct.json" \
  --out-preds "$V3_OUT/cal_s3_direct_preds.jsonl" \
  --view dual --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

$PY route2_v3/eval_calibration_v3.py \
  --model "$S3_ROOT/final" \
  --meta "$TEST_META" \
  --out-json "$V3_OUT/cal_s3_cot.json" \
  --out-preds "$V3_OUT/cal_s3_cot_preds.jsonl" \
  --view dual --thinking 1 --max-tokens 224 --gpus 0,1,2,3,4,5,6,7

echo "=== VeriEEG v3 FULL STAGE 2 + STAGE 3 COMPLETE -> $S3_ROOT/final ==="
