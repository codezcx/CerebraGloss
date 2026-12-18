"""Matched Unified Multi-Corpus Encoder-LLM Hybrid Baseline (`LaBraM + Qwen3.5-4B` / `CBraMod + Qwen3.5-4B`)
on the EXACT Clean VeriEEG v3 9-Dataset Benchmark (6 Supervised Train + 3 Zero-Shot External Hospitals).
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2", "baselines"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

from eval_suite_v3 import score_v3
from rewards_v3 import format_gt_answer_v3
from train_encoder_llm import EncoderQwenHybrid, collate_raw

V3_DIR = os.path.join(REPO_ROOT, "data", "route2_v3")
V3_CACHE = os.path.join(V3_DIR, "raw_cache")


def build_raw_prompt_v3(row: Dict) -> str:
    task = row["task"]
    ch_str = ", ".join(row["ch_names"])
    dur_s = float(row.get("dur_s", 10.0))
    n_ch = int(row["n_ch"])
    head = f"The preceding EEG embeddings encode a {dur_s:.0f}-second, {n_ch}-channel clinical scalp EEG (channels: {ch_str}). "
    if task == "tusz":
        body = (
            "Determine whether an electrographic seizure is present, and if so its type "
            "(fnsz, gnsz, cpsz, absz, or tcsz) and involved electrodes. "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>seizure: yes; type: <type>; channels: <CH1,CH2,...></answer> or "
            "<answer>seizure: no; type: bckg; channels: none</answer>."
        )
    elif task in ("chbmit", "siena"):
        body = (
            "Determine whether an electrographic seizure is present in this scalp EEG segment. "
            "Output strictly inside <answer>...</answer> as: "
            "<answer>seizure: yes; channels: <CH1,CH2,...></answer> or "
            "<answer>seizure: no; channels: none</answer>."
        )
    elif task in ("hmc", "sleepedf"):
        body = (
            "Determine the sleep stage from the EEG (W, N1, N2, N3, or REM). "
            "Output strictly inside <answer>...</answer> as: <answer>stage: <W|N1|N2|N3|REM></answer>."
        )
    elif task == "tuab":
        body = (
            "Determine whether this routine clinical scalp EEG segment is normal or abnormal. "
            "Output strictly inside <answer>...</answer> as: <answer>status: <normal|abnormal></answer>."
        )
    elif task == "tuev":
        body = (
            "Classify the primary electrographic event: spsw, gped, pled, eyem, artf, or bckg. "
            "Output strictly inside <answer>...</answer> as: <answer>event: <spsw|gped|pled|eyem|artf|bckg></answer>."
        )
    elif task == "eegmat":
        body = (
            "Determine whether this EEG segment reflects resting baseline (rest) or mental arithmetic workload (arithmetic). "
            "Output strictly inside <answer>...</answer> as: <answer>state: <rest|arithmetic></answer>."
        )
    elif task == "adftd":
        body = (
            "Determine the clinical diagnostic group: ad (Alzheimer's disease), ftd (frontotemporal dementia), or cn (normal control). "
            "Output strictly inside <answer>...</answer> as: <answer>diagnosis: <ad|ftd|cn></answer>."
        )
    else:
        raise ValueError(task)
    return head + body


class RawEEGLLMV3Dataset(Dataset):
    def __init__(self, split: str, tokenizer, max_text_len: int = 256, upsample_min_cls: int = 1600, seed: int = 42):
        self.tok = tokenizer
        self.split = split
        self.max_text_len = max_text_len

        if split == "train":
            self.arrays: Dict[str, np.ndarray] = {}
            self.id_to_arr: Dict[str, Tuple[str, int]] = {}
            for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd"):
                self.arrays[t] = np.load(os.path.join(V3_CACHE, f"{t}_train_X.npy"), mmap_mode="r")
                meta_t = json.load(open(os.path.join(V3_CACHE, f"{t}_train_meta.json")))
                for i, sid in enumerate(meta_t["id"]):
                    self.id_to_arr[sid] = (t, i)

            raw_rows = [json.loads(l) for l in open(os.path.join(V3_DIR, "train_meta.jsonl"))]
            by_tl = defaultdict(list)
            for r in raw_rows:
                if r["id"] in self.id_to_arr:
                    by_tl[(r["task"], str(r["label"]))].append(r)

            self.items: List[Dict] = []
            for (_, _), pool in sorted(by_tl.items()):
                self.items.extend(pool)
                if upsample_min_cls > 0 and len(pool) < upsample_min_cls:
                    need = upsample_min_cls - len(pool)
                    self.items.extend([pool[i % len(pool)] for i in range(need)])
            random.Random(seed).shuffle(self.items)
        else:
            self.items = [json.loads(l) for l in open(os.path.join(V3_DIR, "test_meta.jsonl"))]

    def __len__(self) -> int:
        return len(self.items)

    def _get_signal(self, row: Dict) -> np.ndarray:
        if self.split == "train":
            t, idx = self.id_to_arr[row["id"]]
            seg = np.array(self.arrays[t][idx], dtype=np.float32, copy=True)
        else:
            seg = np.load(row["npy_path"]).astype(np.float32)
        return np.clip(seg / 100.0, -15.0, 15.0).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict:
        row = self.items[idx]
        sig = self._get_signal(row)
        prompt_txt = build_raw_prompt_v3(row)
        msgs = [{"role": "user", "content": prompt_txt}]
        p_str = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = self.tok(p_str, add_special_tokens=False).input_ids
        if self.split == "test":
            return {"row": row, "sig": sig, "ch_names": row["ch_names"], "prompt_ids": p_ids}

        ans_str = format_gt_answer_v3(row) + (self.tok.eos_token or "<|im_end|>")
        a_ids = self.tok(ans_str, add_special_tokens=False).input_ids
        full_ids = (p_ids + a_ids)[: self.max_text_len]
        labels = ([-100] * len(p_ids) + a_ids)[: self.max_text_len]
        return {"sig": sig, "ch_names": row["ch_names"], "input_ids": full_ids, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["cbramod", "labram"], default="labram")
    ap.add_argument("--llm", default=os.path.join(REPO_ROOT, "models", "Qwen3.5-4B"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr-llm", type=float, default=1.5e-4)
    ap.add_argument("--lr-enc", type=float, default=1.0e-4)
    ap.add_argument("--lr-proj", type=float, default=3.0e-4)
    ap.add_argument("--lora-r", type=int, default=64)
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

    random.seed(a.seed + local_rank)
    np.random.seed(a.seed + local_rank)
    torch.manual_seed(a.seed + local_rank)

    os.makedirs(a.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.llm, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    ds_tr = RawEEGLLMV3Dataset("train", tok, seed=a.seed)
    sampler = DistributedSampler(ds_tr, num_replicas=world_size, rank=local_rank, shuffle=True, seed=a.seed) if world_size > 1 else None
    loader = DataLoader(ds_tr, batch_size=a.micro_bs, shuffle=(sampler is None), sampler=sampler,
                        num_workers=4, collate_fn=collate_raw, drop_last=True)

    model = EncoderQwenHybrid(a.encoder, a.llm, lora_r=a.lora_r, lora_alpha=a.lora_r * 2.0).to(device)
    if a.grad_ckpt:
        model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.llm.enable_input_require_grads()

    tag = f"v3_{a.encoder.upper()}+Qwen3.5-4B"
    if is_main:
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[{tag}] train_samples={len(ds_tr)} trainable={n_tr/1e6:.2f}M epochs={a.epochs} eff_bs={a.micro_bs*a.grad_accum*world_size}", flush=True)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=(a.encoder == "labram")) if world_size > 1 else model
    raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model

    enc_params = [p for p in raw_model.encoder.parameters() if p.requires_grad]
    proj_params = list(raw_model.projector.parameters()) + [raw_model.spatial_type, raw_model.temporal_type]
    llm_params = [p for p in raw_model.llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": a.lr_enc},
        {"params": proj_params, "lr": a.lr_proj},
        {"params": llm_params, "lr": a.lr_llm},
    ], weight_decay=0.01, betas=(0.9, 0.95))

    total_opt_steps = max(1, (len(loader) * a.epochs) // a.grad_accum)
    warmup = max(1, int(0.05 * total_opt_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_opt_steps - warmup))))
    )

    t0 = time.time()
    opt_step = 0
    for ep in range(1, a.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        ddp_model.train()
        opt.zero_grad(set_to_none=True)
        loss_acc, cnt = 0.0, 0
        for step, batch in enumerate(loader, 1):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = ddp_model(batch["sigs"], batch["ch_names"], batch["input_ids"], batch["labels"])
            (loss / a.grad_accum).backward()
            loss_acc += float(loss.item())
            cnt += 1
            if step % a.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if is_main and (opt_step % 50 == 0 or opt_step == 1):
                    print(f"  [{tag} ep {ep}/{a.epochs} step {opt_step}/{total_opt_steps}] loss={loss_acc/max(1,cnt):.4f} elapsed={time.time()-t0:.0f}s", flush=True)
                    loss_acc, cnt = 0.0, 0

    if world_size > 1:
        dist.barrier()

    raw_model.eval()
    ds_te = RawEEGLLMV3Dataset("test", tok)
    shard_indices = list(range(local_rank, len(ds_te), world_size))
    local_preds = []
    for i in range(0, len(shard_indices), 16):
        idxs = shard_indices[i : i + 16]
        items = [ds_te[j] for j in idxs]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = raw_model.generate_batch([torch.from_numpy(x["sig"]) for x in items],
                                               [x["ch_names"] for x in items], [x["prompt_ids"] for x in items], max_new_tokens=64)
        for item, g in zip(items, gen_ids):
            local_preds.append({"id": item["row"]["id"], "task": item["row"]["task"], "text": tok.decode(g, skip_special_tokens=True).strip()})

    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_preds)
        all_preds = [x for part in gathered for x in part]
    else:
        all_preds = local_preds

    if is_main:
        meta_by_id = {r["id"]: r for r in ds_te.items}
        s = score_v3(meta_by_id, all_preds)
        summary = {"name": tag, "elapsed_s": round(time.time() - t0, 1), "summary": s}
        with open(os.path.join(a.out_dir, "predictions.jsonl"), "w") as f:
            for x in all_preds:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        ag = s["aggregates"]
        print(f"\n>>> FINISHED {tag} ({time.time()-t0:.1f}s) | InDom6={ag['mean_indomain_6']:.2f} | "
              f"0Shot3={ag['mean_zeroshot_3']:.2f} | All9={ag['mean_all_9']:.2f} | Legacy4={ag['mean_legacy_4']:.2f}\n", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
