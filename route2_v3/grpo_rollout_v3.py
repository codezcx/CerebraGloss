"""Clean 8-GPU On-Policy Dual-Mode Grounded-GRPO Rollout Generator for VeriEEG v3 (All 6 Supervised Corpora).

Zero prompt-tau hacks, zero synthetic corruptions!
Samples strictly class-balanced prompts across all 6 real supervised corpora (TUSZ, HMC, TUAB, TUEV, EEGMAT, ADFTD),
generates G=8 on-policy rollouts per prompt via 8-GPU vLLM, scores every rollout with strictly [0, 1]-bounded
`compute_v3_reward` (verifiable clinical outcome + visual-evidence grounding), and keeps contrastive groups
for pure symmetric GRPO policy optimization.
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

from prompts_v3 import build_prompt_v3
from rewards_v3 import compute_v3_reward


def sample_balanced_v3(rows: List[Dict], quotas: Dict[str, int], seed: int) -> List[Dict]:
    rng = random.Random(seed)
    by_tl = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_tl[r["task"]][str(r["label"])].append(r)

    chosen = []
    for task, n_t in quotas.items():
        if n_t <= 0 or task not in by_tl:
            continue
        lbls = sorted(by_tl[task].keys())
        per_l = max(1, n_t // len(lbls))
        for lbl in lbls:
            pool = list(by_tl[task][lbl])
            rng.shuffle(pool)
            chosen.extend(pool[:per_l])
    rng.shuffle(chosen)
    return chosen


def _worker_rollout(rank: int, gpu_id: str, model_path: str, items: List[Dict],
                    view: str, thinking: bool, group_size: int, max_tokens: int,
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
        img = Image.open(it["dual_png"] if view == "dual" else it["wave_png"]).convert("RGB")
        p_txt = build_prompt_v3(it["task"], int(it["n_ch"]), float(it.get("dur_s", 10.0)), view=view, use_protocol=True)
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
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v3", "train_meta.jsonl"))
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--view", choices=["dual", "wave"], default="dual")
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--use-grounding", type=int, default=1)
    ap.add_argument("--n-tusz", type=int, default=300)
    ap.add_argument("--n-hmc", type=int, default=350)
    ap.add_argument("--n-tuab", type=int, default=300)
    ap.add_argument("--n-tuev", type=int, default=360)
    ap.add_argument("--n-eegmat", type=int, default=240)
    ap.add_argument("--n-adftd", type=int, default=300)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seed", type=int, default=3100)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.meta)]
    quotas = {
        "tusz": a.n_tusz, "hmc": a.n_hmc, "tuab": a.n_tuab,
        "tuev": a.n_tuev, "eegmat": a.n_eegmat, "adftd": a.n_adftd,
    }
    batch = sample_balanced_v3(rows, quotas, a.seed)
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    n_gpu = len(gpus)
    shards = [batch[i::n_gpu] for i in range(n_gpu)]

    t0 = time.time()
    thinking = bool(a.thinking)
    print(f"[grpo_rollout_v3] model={a.model} thinking={thinking} prompts={len(batch)} G={a.group_size} seed={a.seed}", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_rollout,
                    args=(r, gpus[r], a.model, shards[r], a.view, thinking, a.group_size, a.max_tokens, a.temperature, q))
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
        img_path = it["dual_png"] if a.view == "dual" else it["wave_png"]
        comps = list(g["completions"])
        rews, infos = [], []
        for comp in comps:
            r, info = compute_v3_reward(it["task"], comp, it, use_grounding=bool(a.use_grounding))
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
                "id": it["id"], "task": it["task"], "thinking": thinking,
                "image": img_path, "prompt": g["prompt"],
                "priv_prompt": "", "use_opsd": False,
                "completion": comp, "reward": round(float(rew), 4),
                "advantage": round(float(np.clip(adv, -3.0, 3.0)), 4),
                "outcome": info["outcome"],
            })

    os.makedirs(os.path.dirname(os.path.abspath(a.out_jsonl)), exist_ok=True)
    with open(a.out_jsonl, "w") as f:
        for r in rollout_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mean_all = float(np.mean(all_rewards)) if all_rewards else 0.0
    print(f"[grpo_rollout_v3] Done in {time.time()-t0:.1f}s | mean_reward={mean_all:.4f} | "
          f"contrastive_groups={kept_groups}/{len(raw_groups)} -> {len(rollout_rows)} samples | outcomes={dict(outcomes)}", flush=True)
    for t in sorted(by_task_ok.keys()):
        c = by_task_ok[t]
        tot = sum(c.values())
        print(f"  {t:7s}: acc={c['correct']/max(1,tot)*100:5.1f}% ({c['correct']}/{tot}) | inv={c['invalid']}", flush=True)


if __name__ == "__main__":
    main()
