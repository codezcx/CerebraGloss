#!/usr/bin/env bash
set -euo pipefail

export NCCL_NVLS_ENABLE=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY_VLLM=/inspire/hdd/global_user/zhangchenxi-253108310322/EEGAgentBench/.venv_vllm/bin/python
TORCHRUN=/inspire/hdd/global_user/zhangchenxi-253108310322/EEGAgentBench/.venv_vllm/bin/torchrun
PY_CPU=/inspire/hdd/global_user/zhangchenxi-253108310322/miniconda3/envs/neuroai/bin/python

V4_DATA="data/route2_v4"
V4_OUT="outputs/route2_v4"
TRAIN_META="$V4_DATA/train_meta.jsonl"
TEST_META="$V4_DATA/test_meta.jsonl"
COT_JSONL="$V4_DATA/concise_cot_full_replay_v4.jsonl"

S1_DIR="$V4_OUT/stage1_dual_v4"
S2_DIR="$V4_OUT/stage2_full_replay_v4"
S3_ROOT="$V4_OUT/stage3_dual_grounded_grpo_v4"

mkdir -p "$V4_DATA" "$V4_OUT" "$S3_ROOT"

echo "============================================================"
echo "  [1/5] Render 57,348 Crisp 1344x864 v4 Clinical Multi-View Panels"
echo "============================================================"
if [ ! -f "$TRAIN_META" ] || [ ! -f "$TEST_META" ]; then
  $PY_CPU route2_v4/render_v4_dataset.py --workers 64
else
  echo "  -> Already rendered: $TRAIN_META & $TEST_META"
fi

echo "============================================================"
echo "  [2/5] VeriEEG v4 Stage 1: Dual-View SFT (8x H100, 2 Epochs)"
echo "============================================================"
if [ ! -f "$S1_DIR/config.json" ]; then
  $TORCHRUN --nproc_per_node=8 --master_port=29801 route2_v4/train_sft_v4.py \
    --base-model models/Qwen3.5-4B \
    --mode stage1 \
    --meta "$TRAIN_META" \
    --epochs 2 \
    --micro-bs 2 \
    --grad-accum 4 \
    --lr 1.0e-4 \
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
fi

$PY_VLLM route2_v4/eval_suite_v4.py \
  --model "$S1_DIR" --meta "$TEST_META" \
  --out-dir "$V4_OUT/eval_s1_direct" \
  --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

$PY_VLLM route2_v4/eval_calibration_v4.py \
  --model "$S1_DIR" --meta "$TEST_META" \
  --out-json "$V4_OUT/cal_s1_direct.json" \
  --out-preds "$V4_OUT/cal_s1_direct_preds.jsonl" \
  --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

echo "============================================================"
echo "  [3/5] VeriEEG v4 Stage 2: Zero-API CoT Synth + 100% Full-Replay SFT"
echo "============================================================"
if [ ! -f "$COT_JSONL" ]; then
  $PY_VLLM route2_v4/synth_concise_cot_v4.py \
    --model models/Qwen3.5-4B \
    --meta "$TRAIN_META" \
    --out-jsonl "$COT_JSONL" \
    --cot-per-task 3600 \
    --upsample-direct-min-cls 1600 \
    --gpus 0,1,2,3,4,5,6,7 \
    --seed 42
fi

if [ ! -f "$S2_DIR/config.json" ]; then
  $TORCHRUN --nproc_per_node=8 --master_port=29811 route2_v4/train_sft_v4.py \
    --base-model "$S1_DIR" \
    --mode jsonl \
    --sft-jsonl "$COT_JSONL" \
    --thinking 1 \
    --epochs 1 \
    --micro-bs 2 \
    --grad-accum 4 \
    --lr 6.0e-5 \
    --lora-r 32 \
    --lora-alpha 64 \
    --include-visual 0 \
    --unfreeze-merger 0 \
    --answer-weight 6.0 \
    --grad-ckpt 0 \
    --num-workers 8 \
    --seed 42 \
    --out-dir "$S2_DIR"
fi

$PY_VLLM route2_v4/eval_suite_v4.py \
  --model "$S2_DIR" --meta "$TEST_META" \
  --out-dir "$V4_OUT/eval_s2_direct" \
  --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

$PY_VLLM route2_v4/eval_suite_v4.py \
  --model "$S2_DIR" --meta "$TEST_META" \
  --out-dir "$V4_OUT/eval_s2_cot" \
  --thinking 1 --max-tokens 224 --gpus 0,1,2,3,4,5,6,7

echo "============================================================"
echo "  [4/5] VeriEEG v4 Stage 3: Dual-Mode Grounded-GRPO + Consistency Gate + Direct SFT Anchor"
echo "============================================================"
LORA_CKPT="$S3_ROOT/lora_state.pt"
CUR_MODEL="$S2_DIR"
LRS=(1.8e-5 1.2e-5 0.8e-5)
ROUNDS=${#LRS[@]}

for idx in $(seq 0 $((ROUNDS - 1))); do
  R=$((idx + 1))
  LR="${LRS[$idx]}"
  echo "------------------------------------------------------------"
  echo "  Stage 3 Round $R / $ROUNDS | lr=$LR | policy=$CUR_MODEL"
  echo "------------------------------------------------------------"
  ROLL_COT="$S3_ROOT/rollouts_r${R}_cot.jsonl"
  ROLL_DIR="$S3_ROOT/rollouts_r${R}_direct.jsonl"
  ROLL_ALL="$S3_ROOT/rollouts_r${R}.jsonl"
  NEXT_MODEL="$S3_ROOT/ckpt_r${R}"

  $PY_VLLM route2_v4/grpo_rollout_v4.py \
    --model "$CUR_MODEL" --meta "$TRAIN_META" --out-jsonl "$ROLL_COT" \
    --thinking 1 --use-grounding 1 \
    --n-tusz 320 --n-hmc 360 --n-tuab 300 --n-tuev 360 --n-eegmat 260 --n-adftd 300 \
    --group-size 8 --max-tokens 224 --temperature 0.85 \
    --gpus 0,1,2,3,4,5,6,7 --seed $((4100 + R * 47))

  $PY_VLLM route2_v4/grpo_rollout_v4.py \
    --model "$CUR_MODEL" --meta "$TRAIN_META" --out-jsonl "$ROLL_DIR" \
    --thinking 0 --use-grounding 1 \
    --n-tusz 260 --n-hmc 300 --n-tuab 240 --n-tuev 300 --n-eegmat 220 --n-adftd 240 \
    --emit-direct-anchor 1800 \
    --group-size 8 --max-tokens 96 --temperature 0.85 \
    --gpus 0,1,2,3,4,5,6,7 --seed $((4500 + R * 53))

  $PY_CPU - "$ROLL_COT" "$ROLL_DIR" "$ROLL_ALL" $((4900 + R)) <<'EOF'
import random, sys
cot_p, dir_p, out_p, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
lines = open(cot_p).readlines() + open(dir_p).readlines()
random.Random(seed).shuffle(lines)
with open(out_p, "w") as f:
    f.writelines(lines)
print(f"[merge_rollouts_v4] Merged {len(lines)} RL + Direct-SFT-Anchor rows -> {out_p}", flush=True)
EOF

  $TORCHRUN --nproc_per_node=8 --master_port=$((29830 + R)) route2_v4/grpo_update_v4.py \
    --ref-model "$S2_DIR" \
    --rollout-jsonl "$ROLL_ALL" \
    --lora-ckpt "$LORA_CKPT" \
    --out-merged "$NEXT_MODEL" \
    --max-comp-len 288 \
    --lr "$LR" \
    --beta-kl 0.04 \
    --sft-anchor-weight 0.25 \
    --clip-eps 0.20 \
    --micro-bs 2 \
    --grad-accum 4 \
    --lora-r 32 \
    --lora-alpha 64 \
    --grad-ckpt 1 \
    --seed $((4800 + R * 31))

  $PY_VLLM route2_v4/eval_suite_v4.py \
    --model "$NEXT_MODEL" --meta "$TEST_META" \
    --out-dir "$V4_OUT/eval_s3_r${R}_direct" \
    --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

  $PY_VLLM route2_v4/eval_suite_v4.py \
    --model "$NEXT_MODEL" --meta "$TEST_META" \
    --out-dir "$V4_OUT/eval_s3_r${R}_cot" \
    --thinking 1 --max-tokens 224 --gpus 0,1,2,3,4,5,6,7

  CUR_MODEL="$NEXT_MODEL"
done

ln -sfn "ckpt_r${ROUNDS}" "$S3_ROOT/final"

echo "============================================================"
echo "  [5/5] Final Calibration + Causal Faithfulness Audit"
echo "============================================================"
$PY_VLLM route2_v4/eval_calibration_v4.py \
  --model "$S3_ROOT/final" --meta "$TEST_META" \
  --out-json "$V4_OUT/cal_s3_direct.json" \
  --out-preds "$V4_OUT/cal_s3_direct_preds.jsonl" \
  --thinking 0 --max-tokens 96 --gpus 0,1,2,3,4,5,6,7

$PY_VLLM route2_v4/eval_calibration_v4.py \
  --model "$S3_ROOT/final" --meta "$TEST_META" \
  --out-json "$V4_OUT/cal_s3_cot.json" \
  --out-preds "$V4_OUT/cal_s3_cot_preds.jsonl" \
  --thinking 1 --max-tokens 224 --gpus 0,1,2,3,4,5,6,7

$PY_VLLM route2_v4/eval_faithfulness_v4.py \
  --model "$S3_ROOT/final" \
  --preds-jsonl "$V4_OUT/eval_s3_r3_cot/predictions.jsonl" \
  --meta "$TEST_META" \
  --out-dir "$V4_OUT/faithfulness_s3_r3_cot" \
  --thinking 1 --max-tokens 224 --gpus 0,1,2,3,4,5,6,7

echo "=== VERIEEG v4 COMPLETE END-TO-END PIPELINE FINISHED -> $V4_OUT ==="
