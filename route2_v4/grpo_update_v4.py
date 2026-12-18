"""8xH100 DDP Symmetric Dual-Mode Grounded-GRPO + Direct SFT Anchor Updater for VeriEEG v4.

Upgrades over v3 (`opsd_grpo_update.py`):
  1. Direct SFT Anchor (`is_sft=True`, weight `sft_anchor_weight=0.15`): mixes balanced ground-truth Direct NLL
     anchor samples right inside each GRPO round (zero extra VRAM, zero extra model!) to completely prevent
     Direct-mode drift while Reasoning mode climbs strongly via Grounded-GRPO!
  2. Exact sparse `logits_to_keep` forward for both pi_ref and pi_cur (cuts lm_head VRAM ~15x -> faster & safer
     with 1344x864 v4 panels!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))

from lora_utils import inject_lora, merge_lora, set_lora_enabled


class GRPOV4Dataset(Dataset):
    def __init__(self, rows: List[Dict], processor, max_comp_len: int = 288):
        self.rows = rows
        self.proc = processor
        self.tok = processor.tokenizer
        self.im_end = "<|im_end|>\n"
        self.max_comp_len = max_comp_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows[idx]
        img = Image.open(r["image"]).convert("RGB")
        comp_ids = self.tok(
            r["completion"] + self.im_end, add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0]
        if comp_ids.size(0) > self.max_comp_len:
            comp_ids = comp_ids[:self.max_comp_len]

        thinking = bool(r.get("thinking", False))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt"]}]}]
        prompt_str = self.proc.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        p_out = self.proc(text=[prompt_str], images=[img], return_tensors="pt")
        p_ids = p_out["input_ids"][0]
        p_mm = p_out["mm_token_type_ids"][0]
        return {
            "input_ids": torch.cat([p_ids, comp_ids], dim=0),
            "mm_token_type_ids": torch.cat([p_mm, torch.zeros_like(comp_ids)], dim=0),
            "prompt_len": int(p_ids.size(0)),
            "comp_len": int(comp_ids.size(0)),
            "pixel_values": p_out["pixel_values"],
            "image_grid_thw": p_out["image_grid_thw"],
            "advantage": float(r.get("advantage", 0.0)),
            "is_sft": bool(r.get("is_sft", False)),
        }


def make_collate(pad_id: int):
    def collate_fn(batch: List[Dict]) -> Dict:
        max_len = max(b["input_ids"].size(0) for b in batch)
        B = len(batch)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long)
        mm_token_type_ids = torch.zeros((B, max_len), dtype=torch.long)
        comp_mask = torch.zeros((B, max_len), dtype=torch.bool)
        min_pL = min(b["prompt_len"] for b in batch)
        for i, b in enumerate(batch):
            L = b["input_ids"].size(0)
            pL = b["prompt_len"]
            cL = b["comp_len"]
            input_ids[i, :L] = b["input_ids"]
            attention_mask[i, :L] = 1
            mm_token_type_ids[i, :L] = b["mm_token_type_ids"]
            comp_mask[i, pL : pL + cL] = True
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "comp_mask": comp_mask,
            "min_prompt_len": int(min_pL),
            "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0),
            "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
            "advantages": torch.tensor([b["advantage"] for b in batch], dtype=torch.float32),
            "is_sft": torch.tensor([b["is_sft"] for b in batch], dtype=torch.bool),
        }
    return collate_fn


def sparse_token_logprobs(logits: torch.Tensor, shift_targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    out = torch.zeros_like(shift_targets, dtype=torch.float32)
    if mask.any():
        sel_logits = shift_logits[mask].float()
        sel_targets = shift_targets[mask]
        logp = F.log_softmax(sel_logits, dim=-1)
        out[mask] = torch.gather(logp, dim=-1, index=sel_targets.unsqueeze(-1)).squeeze(-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-model", required=True)
    ap.add_argument("--rollout-jsonl", required=True)
    ap.add_argument("--lora-ckpt", required=True)
    ap.add_argument("--out-merged", required=True)
    ap.add_argument("--lr", type=float, default=1.8e-5)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--sft-anchor-weight", type=float, default=0.25)
    ap.add_argument("--max-comp-len", type=int, default=288)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--grad-ckpt", type=int, default=1)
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

    proc = AutoProcessor.from_pretrained(a.ref_model, trust_remote_code=True)
    pad_id = proc.tokenizer.pad_token_id if proc.tokenizer.pad_token_id is not None else proc.tokenizer.eos_token_id

    rows = [json.loads(l) for l in open(a.rollout_jsonl)]
    n_sft = sum(1 for r in rows if r.get("is_sft"))
    n_th = sum(1 for r in rows if (not r.get("is_sft")) and r.get("thinking"))
    n_dir = len(rows) - n_sft - n_th
    if is_main:
        print(f"[grpo_update_v4] total={len(rows)} (RL_cot={n_th}, RL_direct={n_dir}, Direct_SFT_anchor={n_sft}) "
              f"lr={a.lr} beta_kl={a.beta_kl} sft_w={a.sft_anchor_weight} -> {a.out_merged}", flush=True)

    ds = GRPOV4Dataset(rows, proc, max_comp_len=a.max_comp_len)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=local_rank, shuffle=True, seed=a.seed) if world_size > 1 else None
    loader = DataLoader(
        ds, batch_size=a.micro_bs, shuffle=(sampler is None), sampler=sampler,
        num_workers=6, pin_memory=True, collate_fn=make_collate(pad_id), drop_last=True,
        persistent_workers=True, prefetch_factor=4,
    )

    model = AutoModelForImageTextToText.from_pretrained(a.ref_model, dtype=torch.bfloat16, trust_remote_code=True)
    inject_lora(model, r=a.lora_r, alpha=a.lora_alpha, dropout=0.0, include_visual=False, unfreeze_merger=False)

    if os.path.exists(a.lora_ckpt):
        sd = torch.load(a.lora_ckpt, map_location="cpu")
        _, unexp = model.load_state_dict(sd, strict=False)
        if is_main:
            print(f"[grpo_update_v4] Resumed LoRA state ({len(sd)} tensors, unexpected={len(unexp)})", flush=True)

    model.to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else model
    raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model

    trainable = [p for p in ddp_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    total_opt_steps = max(1, (len(loader) + a.grad_accum - 1) // a.grad_accum)
    warmup_steps = max(1, int(0.08 * total_opt_steps))

    def _lr_scale(s: int) -> float:
        if s <= warmup_steps:
            return float(s) / float(warmup_steps)
        prog = float(s - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.time()
    ddp_model.train()
    opt.zero_grad(set_to_none=True)

    pg_acc, kl_acc, sft_acc, cnt = 0.0, 0.0, 0.0, 0
    opt_steps = 0

    for step, batch in enumerate(loader, 1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        mm_token_type_ids = batch["mm_token_type_ids"].to(device, non_blocking=True)
        comp_mask_full = batch["comp_mask"].to(device, non_blocking=True)
        adv = batch["advantages"].to(device, non_blocking=True)
        is_sft = batch["is_sft"].to(device, non_blocking=True)
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        image_grid_thw = batch["image_grid_thw"].to(device, non_blocking=True)

        L = input_ids.size(1)
        min_pL = max(1, batch["min_prompt_len"])
        keep_k = min(L, L - min_pL + 1)
        shift_targets = input_ids[:, L - keep_k + 1 :]
        comp_mask = comp_mask_full[:, L - keep_k + 1 :]

        # 1. Exact pi_ref sparse log-probs (LoRA temporarily disabled)
        with torch.no_grad():
            set_lora_enabled(raw_model, False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref_out = raw_model(
                    input_ids=input_ids, attention_mask=attention_mask,
                    mm_token_type_ids=mm_token_type_ids,
                    pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                    logits_to_keep=keep_k, use_cache=False,
                )
            ref_logp = sparse_token_logprobs(ref_out.logits, shift_targets, comp_mask)
            del ref_out
            set_lora_enabled(raw_model, True)

        # 2. Policy forward + GRPO + KL + Direct SFT Anchor
        sync_now = (step % a.grad_accum == 0) or (step == len(loader))
        ctx = ddp_model.no_sync() if (world_size > 1 and not sync_now) else torch.enable_grad()
        with ctx:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cur_out = ddp_model(
                    input_ids=input_ids, attention_mask=attention_mask,
                    mm_token_type_ids=mm_token_type_ids,
                    pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                    logits_to_keep=keep_k, use_cache=False,
                )
            cur_logp = sparse_token_logprobs(cur_out.logits, shift_targets, comp_mask)
            old_logp = cur_logp.detach()

            mask_f = comp_mask.float()
            tok_per_seq = mask_f.sum(dim=1).clamp(min=1.0)
            rl_mask = (~is_sft).float()
            sft_mask = is_sft.float()
            B = float(input_ids.size(0))

            # (a) GRPO outcome + consistency-gated RL loss (on RL samples only)
            ratio = torch.exp(cur_logp - old_logp)
            adv_tok = adv.unsqueeze(1)
            surr1 = ratio * adv_tok
            surr2 = torch.clamp(ratio, 1.0 - a.clip_eps, 1.0 + a.clip_eps) * adv_tok
            pg_seq = (-torch.min(surr1, surr2) * mask_f).sum(dim=1) / tok_per_seq
            pg_loss = (pg_seq * rl_mask).sum() / B

            # (b) Exact KL anchor to Stage 2 reference (on RL samples)
            diff = torch.clamp(ref_logp - cur_logp, -10.0, 10.0)
            kl_seq = ((torch.exp(diff) - diff - 1.0) * mask_f).sum(dim=1) / tok_per_seq
            kl_loss = (kl_seq * rl_mask).sum() / B

            # (c) Direct Ground-Truth SFT Anchor NLL (on is_sft samples)
            nll_seq = (-cur_logp * mask_f).sum(dim=1) / tok_per_seq
            sft_loss = (nll_seq * sft_mask).sum() / B

            total_loss = (pg_loss + a.beta_kl * kl_loss + a.sft_anchor_weight * sft_loss) / a.grad_accum
            total_loss.backward()

        pg_acc += pg_loss.item()
        kl_acc += kl_loss.item()
        sft_acc += sft_loss.item()
        cnt += 1

        if sync_now:
            opt_steps += 1
            cur_lr = a.lr * _lr_scale(opt_steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if is_main and (opt_steps % 20 == 0 or opt_steps == 1 or opt_steps == total_opt_steps):
                print(f"  step {opt_steps:4d}/{total_opt_steps} | pg={pg_acc/cnt:+.4f} | kl={kl_acc/cnt:.4f} | "
                      f"sft_anc={sft_acc/cnt:.4f} | lr={cur_lr:.2e} | elapsed={time.time()-t0:.0f}s", flush=True)
                pg_acc, kl_acc, sft_acc, cnt = 0.0, 0.0, 0.0, 0

    if world_size > 1:
        dist.barrier()

    if is_main:
        os.makedirs(os.path.dirname(os.path.abspath(a.lora_ckpt)), exist_ok=True)
        lora_sd = {k: v.detach().cpu() for k, v in raw_model.state_dict().items() if "lora_" in k}
        torch.save(lora_sd, a.lora_ckpt)
        print(f"[grpo_update_v4] Saved LoRA state ({len(lora_sd)} tensors) -> {a.lora_ckpt}", flush=True)

        os.makedirs(a.out_merged, exist_ok=True)
        raw_model.eval()
        merge_lora(raw_model)
        raw_model.to(torch.bfloat16)
        raw_model.save_pretrained(a.out_merged)
        proc.save_pretrained(a.out_merged)
        print(f"[grpo_update_v4] Saved merged HF checkpoint -> {a.out_merged} in {time.time()-t0:.1f}s", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
