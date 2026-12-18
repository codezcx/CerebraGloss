"""8-GPU On-Policy Dual-Mode Grounded-GRPO Rollout Generator for VeriEEG v4.

Upgrades over v3:
  - Uses `prompts_v4.build_prompt_v4` & `rewards_v4.compute_v4_reward` (Hard Polarity Consistency Gate +
    5x stronger balanced TUSZ subtype reward!).
  - Subtype-aware TUSZ sampling so rare seizure subtypes (`absz`, `tcsz`) receive active RL groups.
  - Optional `--emit-direct-anchor N` appends N clean Ground-Truth Direct SFT Anchor samples (`is_sft=True`)
    directly into the rollout file to eliminate the Direct-vs-CoT seesaw during Stage 3!
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v4"))

from prompts_v4 import build_prompt_v4
from rewards_v3 import format_gt_answer_v3
from rewards_v4 import compute_v4_reward


def sample_balanced_v4(rows: List[Dict], quotas: Dict[str, int], seed: int) -> List[Dict]:
    rng = random.Random(seed)
    by_tl = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_tl[r["task"]][str(r["label"])].append(r)

    chosen = []
    for task, n_t in quotas.items():
        if n_t <= 0 or task not in by_tl:
            continue
        if task == "tusz":
            half = n_t // 2
            neg_pool = list(by_tl["tusz"]["0"])
            rng.shuffle(neg_pool)
            chosen.extend(neg_pool[:half])

            # Subtype-balanced positive sampling
            by_st = defaultdict(list)
            for r in by_tl["tusz"]["1"]:
                by_st[str(r.get("seizure_type") or "fnsz")].append(r)
            sts = sorted(by_st.keys())
            per_st = max(1, half // len(sts))
            pos_picked = []
            for st in sts:
                pl = list(by_st[st])
                rng.shuffle(pl)
                pos_picked.extend([pl[i % len(pl)] for i in range(per_st)])
            chosen.extend(pos_picked[:half])
            continue

        lbls = sorted(by_tl[task].keys())
        per_l = max(1, n_t // len(lbls))
        for lbl in lbls:
            pool = list(by_tl[task][lbl])
            rng.shuffle(pool)
            chosen.extend([pool[i % len(pool)] for i in range(per_l)] if len(pool) < per_l else pool[:per_l])

    rng.shuffle(chosen)
    return chosen


def _worker_rollout(rank: int, gpu_id: str, model_path: str, items: List[Dict],
                    thinking: bool, group_size: int, max_tokens: int,
                    temperature: float, out_queue: mp.Queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.82,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()

    inputs, raw_prompts = [], []
    for it in items:
        img = Image.open(it["dual_png"]).convert("RGB")
        p_txt = build_prompt_v4(it["task"], int(it["n_ch"]), float(it.get("dur_s", 10.0)), use_protocol=True)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p_txt}]}]
        cp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        inputs.append({"prompt": cp, "multi_modal_data": {"image": img}})
        raw_prompts.append(p_txt)

    sp = SamplingParams(n=group_size, temperature=temperature, top_p=0.95, max_tokens=max_tokens)
    outputs = llm.generate(inputs, sampling_params=sp, use_tqdm=(rank == 0))
    res = [{"item": it, "prompt": p_txt, "completions": [o.text for o in out.outputs]}
           for it, p_txt, out in zip(items, raw_prompts, outputs)]
    out_queue.put((rank, res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v4", "train_meta.jsonl"))
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--use-grounding", type=int, default=1)
    ap.add_argument("--n-tusz", type=int, default=320)
    ap.add_argument("--n-hmc", type=int, default=360)
    ap.add_argument("--n-tuab", type=int, default=300)
    ap.add_argument("--n-tuev", type=int, default=360)
    ap.add_argument("--n-eegmat", type=int, default=260)
    ap.add_argument("--n-adftd", type=int, default=300)
    ap.add_argument("--emit-direct-anchor", type=int, default=0,
                    help="If >0, append this many balanced Ground-Truth Direct SFT Anchor rows (is_sft=True)")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seed", type=int, default=4100)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.meta)]
    quotas = {
        "tusz": a.n_tusz, "hmc": a.n_hmc, "tuab": a.n_tuab,
        "tuev": a.n_tuev, "eegmat": a.n_eegmat, "adftd": a.n_adftd,
    }
    batch = sample_balanced_v4(rows, quotas, a.seed)
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    n_gpu = len(gpus)
    shards = [batch[i::n_gpu] for i in range(n_gpu)]

    t0 = time.time()
    thinking = bool(a.thinking)
    print(f"[grpo_rollout_v4] model={a.model} thinking={thinking} prompts={len(batch)} G={a.group_size} seed={a.seed}", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_rollout,
                    args=(r, gpus[r], a.model, shards[r], thinking, a.group_size, a.max_tokens, a.temperature, q))
        for r in range(n_gpu)
    ]
    for p in procs:
        p.start()
    raw_groups = []
    for _ in range(n_gpu):
        _, res = q.get()
        raw_groups.extend(res)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Rollout worker failed: {p.exitcode}")

    rollout_rows = []
    all_rewards = []
    outcomes = Counter()
    by_task_ok = defaultdict(lambda: Counter())
    kept_groups = 0

    for g in raw_groups:
        it = g["item"]
        img_path = it["dual_png"]
        comps = list(g["completions"])
        rews, infos = [], []
        for comp in comps:
            r, info = compute_v4_reward(it["task"], comp, it, use_grounding=bool(a.use_grounding))
            rews.append(r)
            infos.append(info)
            all_rewards.append(r)
            outcomes[info["outcome"]] += 1
            by_task_ok[it["task"]][info["outcome"]] += 1

        arr = np.array(rews, dtype=np.float64)
        mean_r, std_r = float(np.mean(arr)), float(np.std(arr))
        if std_r < 1e-4:
            continue
        kept_groups += 1
        advs = (arr - mean_r) / (std_r + 1e-4)
        for comp, rew, adv, info in zip(comps, rews, advs, infos):
            rollout_rows.append({
                "id": it["id"], "task": it["task"], "thinking": thinking, "is_sft": False,
                "image": img_path, "prompt": g["prompt"],
                "completion": comp, "reward": round(float(rew), 4),
                "advantage": round(float(np.clip(adv, -3.0, 3.0)), 4),
                "outcome": info["outcome"],
            })

    # Optional clean Direct Ground-Truth SFT Anchor slice to prevent Direct mode drift during Stage 3!
    n_anchor = 0
    if a.emit_direct_anchor > 0:
        per_t = max(1, a.emit_direct_anchor // 6)
        aq = {t: per_t for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd")}
        anc_items = sample_balanced_v4(rows, aq, a.seed + 777)
        for it in anc_items:
            p_txt = build_prompt_v4(it["task"], int(it["n_ch"]), float(it.get("dur_s", 10.0)), use_protocol=True)
            rollout_rows.append({
                "id": it["id"], "task": it["task"], "thinking": False, "is_sft": True,
                "image": it["dual_png"], "prompt": p_txt,
                "completion": format_gt_answer_v3(it), "reward": 1.0,
                "advantage": 0.0, "outcome": "sft_anchor",
            })
            n_anchor += 1

    os.makedirs(os.path.dirname(os.path.abspath(a.out_jsonl)), exist_ok=True)
    with open(a.out_jsonl, "w") as f:
        for r in rollout_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mean_all = float(np.mean(all_rewards)) if all_rewards else 0.0
    print(f"[grpo_rollout_v4] Done in {time.time()-t0:.1f}s | mean_reward={mean_all:.4f} | "
          f"contrastive_groups={kept_groups}/{len(raw_groups)} -> {len(rollout_rows)-n_anchor} RL + {n_anchor} SFT-Anchor | outcomes={dict(outcomes)}", flush=True)
    for t in sorted(by_task_ok.keys()):
        c = by_task_ok[t]
        tot = sum(c.values())
        print(f"  {t:7s}: acc={c['correct']/max(1,tot)*100:5.1f}% ({c['correct']}/{tot}) | incon={c['inconsistent']} | inv={c['invalid']}", flush=True)


if __name__ == "__main__":
    main()
