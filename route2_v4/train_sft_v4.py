"""8xH100 DDP LoRA SFT Trainer for VeriEEG v4 (High-Legibility Regional Multi-View EEG Panel).

Upgrades over v3:
  - Uses `prompts_v4.build_prompt_v4` grounded in all 6 v4 sub-panels (Ant/Post STFTs, PSD+PAF, Biomarkers).
  - Gentle rare TUSZ seizure-subtype upsampling (`absz` -> 250, `tcsz` -> 350) with matched negative padding
    to keep exact 50/50 binary seizure balance while fixing rare subtype starvation.
  - Exact sparse `logits_to_keep` cross-entropy optimization for ultra-fast H100 throughput.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v4"))

from lora_utils import inject_lora, merge_lora
from prompts_v4 import build_prompt_v4
from rewards_v3 import format_gt_answer_v3


def build_stage1_records_v4(meta_path: str, caption_ratio: float = 0.20,
                            upsample_min_cls: int = 1600, seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    rows = [json.loads(line) for line in open(meta_path)]
    assert not any(r.get("is_corrupted", False) for r in rows), "v4 must contain ZERO synthetic corrupted rows!"

    by_tl = defaultdict(list)
    for r in rows:
        by_tl[(r["task"], str(r["label"]))].append(r)

    balanced_rows: List[Dict] = []
    for (task, lbl), pool in sorted(by_tl.items()):
        balanced_rows.extend(pool)
        if upsample_min_cls > 0 and len(pool) < upsample_min_cls:
            need = upsample_min_cls - len(pool)
            balanced_rows.extend([pool[i % len(pool)] for i in range(need)])

    # Gentle rare TUSZ subtype balancing (absz -> 250, tcsz -> 350) + equal TUSZ negative padding for 50/50 parity
    tusz_pos = by_tl.get(("tusz", "1"), [])
    tusz_neg = by_tl.get(("tusz", "0"), [])
    if tusz_pos and tusz_neg:
        by_st = defaultdict(list)
        for r in tusz_pos:
            by_st[str(r.get("seizure_type") or "")].append(r)
        extra_pos = []
        for st, floor_n in (("absz", 250), ("tcsz", 350)):
            pl = by_st.get(st, [])
            if 0 < len(pl) < floor_n:
                extra_pos.extend([pl[i % len(pl)] for i in range(floor_n - len(pl))])
        if extra_pos:
            rng.shuffle(tusz_neg)
            extra_neg = [tusz_neg[i % len(tusz_neg)] for i in range(len(extra_pos))]
            balanced_rows.extend(extra_pos)
            balanced_rows.extend(extra_neg)

    records: List[Dict] = []
    for r in balanced_rows:
        img_path = r["dual_png"]
        dur_s = float(r.get("dur_s", 10.0))
        prompt = build_prompt_v4(r["task"], int(r["n_ch"]), dur_s=dur_s, use_protocol=True)
        ans = format_gt_answer_v3(r)
        records.append({"image": img_path, "prompt": prompt, "completion": ans, "thinking": False})

        if rng.random() < caption_ratio:
            cap_prompt = build_prompt_v4("caption", int(r["n_ch"]), dur_s=dur_s, use_protocol=False)
            records.append({"image": img_path, "prompt": cap_prompt, "completion": r["dsp_caption"], "thinking": False})

    rng.shuffle(records)
    return records


def load_jsonl_records(jsonl_path: str, default_thinking: bool) -> List[Dict]:
    recs = []
    for line in open(jsonl_path):
        d = json.loads(line)
        recs.append({
            "image": d["image"],
            "prompt": d["prompt"],
            "completion": d["completion"],
            "thinking": bool(d.get("thinking", default_thinking)),
        })
    return recs


class EEGSFTDataset(Dataset):
    def __init__(self, records: List[Dict], processor, answer_weight: float = 1.0):
        self.records = records
        self.proc = processor
        self.tok = processor.tokenizer
        self.im_end = "<|im_end|>\n"
        self.answer_weight = float(answer_weight)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        img = Image.open(rec["image"]).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": rec["prompt"]}]}]
        prompt_str = self.proc.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=rec["thinking"]
        )
        p_out = self.proc(text=[prompt_str], images=[img], return_tensors="pt")
        prompt_ids = p_out["input_ids"][0]
        prompt_mm = p_out["mm_token_type_ids"][0]
        comp_ids = self.tok(
            rec["completion"] + self.im_end, add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0]

        input_ids = torch.cat([prompt_ids, comp_ids], dim=0)
        mm_token_type_ids = torch.cat([prompt_mm, torch.zeros_like(comp_ids)], dim=0)
        labels = torch.cat([torch.full_like(prompt_ids, -100), comp_ids], dim=0)

        loss_weights = torch.zeros_like(input_ids, dtype=torch.float32)
        loss_weights[prompt_ids.size(0):] = 1.0
        if self.answer_weight != 1.0 and "<answer>" in rec["completion"]:
            pre_ans = rec["completion"].split("<answer>", 1)[0]
            pre_len = self.tok(pre_ans, add_special_tokens=False, return_tensors="pt")["input_ids"].size(1)
            ans_start = min(input_ids.size(0), prompt_ids.size(0) + pre_len)
            loss_weights[ans_start:] = float(self.answer_weight)

        return {
            "input_ids": input_ids,
            "mm_token_type_ids": mm_token_type_ids,
            "labels": labels,
            "loss_weights": loss_weights,
            "pixel_values": p_out["pixel_values"],
            "image_grid_thw": p_out["image_grid_thw"],
        }


def make_collate(pad_id: int):
    def collate_fn(batch: List[Dict]) -> Dict:
        max_len = max(b["input_ids"].size(0) for b in batch)
        B = len(batch)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long)
        mm_token_type_ids = torch.zeros((B, max_len), dtype=torch.long)
        labels = torch.full((B, max_len), -100, dtype=torch.long)
        loss_weights = torch.zeros((B, max_len), dtype=torch.float32)
        for i, b in enumerate(batch):
            L = b["input_ids"].size(0)
            input_ids[i, :L] = b["input_ids"]
            attention_mask[i, :L] = 1
            mm_token_type_ids[i, :L] = b["mm_token_type_ids"]
            labels[i, :L] = b["labels"]
            loss_weights[i, :L] = b["loss_weights"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "labels": labels,
            "loss_weights": loss_weights,
            "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0),
            "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
        }
    return collate_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=os.path.join(REPO_ROOT, "models", "Qwen3.5-4B"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["stage1", "jsonl"], default="stage1")
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v4", "train_meta.jsonl"))
    ap.add_argument("--sft-jsonl", default="")
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro-bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--include-visual", type=int, default=1)
    ap.add_argument("--unfreeze-merger", type=int, default=1)
    ap.add_argument("--answer-weight", type=float, default=1.0)
    ap.add_argument("--caption-ratio", type=float, default=0.20)
    ap.add_argument("--upsample-min-cls", type=int, default=1600)
    ap.add_argument("--grad-ckpt", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = (local_rank == 0)

    torch.manual_seed(a.seed + local_rank)
    random.seed(a.seed + local_rank)

    proc = AutoProcessor.from_pretrained(a.base_model, trust_remote_code=True)
    pad_id = proc.tokenizer.pad_token_id if proc.tokenizer.pad_token_id is not None else proc.tokenizer.eos_token_id

    if a.mode == "stage1":
        records = build_stage1_records_v4(
            a.meta, caption_ratio=a.caption_ratio, upsample_min_cls=a.upsample_min_cls, seed=a.seed
        )
    else:
        records = load_jsonl_records(a.sft_jsonl, default_thinking=bool(a.thinking))

    if is_main:
        n_th = sum(1 for r in records if r["thinking"])
        print(f"[train_sft_v4] mode={a.mode} records={len(records)} (think={n_th}, direct={len(records)-n_th}) "
              f"epochs={a.epochs} global_bs={a.micro_bs*a.grad_accum*world_size} lr={a.lr} "
              f"vis={a.include_visual} merger={a.unfreeze_merger} ans_w={a.answer_weight} out={a.out_dir}", flush=True)

    ds = EEGSFTDataset(records, proc, answer_weight=a.answer_weight)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=local_rank, shuffle=True, seed=a.seed) if world_size > 1 else None
    loader = DataLoader(
        ds, batch_size=a.micro_bs, shuffle=(sampler is None), sampler=sampler,
        num_workers=a.num_workers, pin_memory=True, collate_fn=make_collate(pad_id), drop_last=True,
        persistent_workers=(a.num_workers > 0), prefetch_factor=(4 if a.num_workers > 0 else None),
    )

    model = AutoModelForImageTextToText.from_pretrained(
        a.base_model, dtype=torch.bfloat16, trust_remote_code=True
    )
    tr_n, tot_n = inject_lora(
        model, r=a.lora_r, alpha=a.lora_alpha, dropout=0.05,
        include_visual=bool(a.include_visual), unfreeze_merger=bool(a.unfreeze_merger),
        visual_only=False,
    )
    model.to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    elif a.include_visual or a.unfreeze_merger:
        model.enable_input_require_grads()

    if is_main:
        print(f"[train_sft_v4] Trainable params: {tr_n/1e6:.2f}M / {tot_n/1e6:.1f}M ({100*tr_n/tot_n:.2f}%)", flush=True)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else model
    trainable_params = [p for p in ddp_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))

    steps_per_epoch = max(1, len(loader) // a.grad_accum)
    total_steps = steps_per_epoch * a.epochs
    warmup_steps = max(5, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.time()
    global_step = 0
    ddp_model.train()

    for ep in range(a.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        acc_cnt = 0

        for step, batch in enumerate(loader, 1):
            loss_weights = batch.pop("loss_weights").to(device, non_blocking=True)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            sync_now = (step % a.grad_accum == 0) or (step == len(loader))
            ctx = ddp_model.no_sync() if (world_size > 1 and not sync_now) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    labels = batch.pop("labels")
                    L = labels.size(1)
                    valid_cols = (labels != -100).any(dim=0).nonzero(as_tuple=False)
                    first_sup = int(valid_cols[0].item()) if valid_cols.numel() > 0 else max(1, L - 1)
                    keep_k = min(L, L - max(1, first_sup) + 1)
                    out = ddp_model(**batch, logits_to_keep=keep_k, use_cache=False)
                    shift_labels = labels[:, L - keep_k + 1 :]
                    shift_w = loss_weights[:, L - keep_k + 1 :]
                    valid_mask = shift_labels != -100
                    valid_logits = out.logits[:, :-1, :][valid_mask].float()
                    valid_labels = shift_labels[valid_mask]
                    tok_loss = torch.nn.functional.cross_entropy(
                        valid_logits, valid_labels, reduction="none"
                    )
                    if a.answer_weight == 1.0:
                        raw_loss = tok_loss.mean()
                    else:
                        valid_w = shift_w[valid_mask]
                        raw_loss = (tok_loss * valid_w).sum() / valid_w.sum().clamp(min=1.0)
                    loss = raw_loss / a.grad_accum
                loss.backward()

            run_loss += loss.item() * a.grad_accum
            acc_cnt += 1

            if sync_now:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                if is_main and (global_step % 25 == 0 or global_step == 1 or global_step == total_steps):
                    avg_l = run_loss / max(1, acc_cnt)
                    lr_now = sched.get_last_lr()[0]
                    print(f"  ep {ep+1}/{a.epochs} | step {global_step:4d}/{total_steps} | "
                          f"loss={avg_l:.4f} | lr={lr_now:.2e} | elapsed={time.time()-t0:.0f}s", flush=True)
                    run_loss = 0.0
                    acc_cnt = 0

    if world_size > 1:
        dist.barrier()

    if is_main:
        print(f"[train_sft_v4] Merging LoRA weights and saving clean HF checkpoint -> {a.out_dir}", flush=True)
        os.makedirs(a.out_dir, exist_ok=True)
        raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
        raw_model.eval()
        merge_lora(raw_model)
        raw_model.to(torch.bfloat16)
        raw_model.save_pretrained(a.out_dir)
        proc.save_pretrained(a.out_dir)
        print(f"[train_sft_v4] DONE in {time.time()-t0:.1f}s -> {a.out_dir}", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
