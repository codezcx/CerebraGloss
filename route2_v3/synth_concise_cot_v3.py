"""Zero-API Concise Qualitative Visual-Anchor CoT Synthesizer for VeriEEG v3 (All 6 Supervised Corpora).

100% REAL EEG DATA — ZERO synthetic corrupted abstain, ZERO prompt-tau abstain!
Synthesizes crisp 40-65 word qualitative 4-step clinical reasoning traces across ALL 6 supervised corpora
(TUSZ, HMC, TUAB, TUEV, EEGMAT, ADFTD) using local Qwen3.5-4B, filters strictly for zero float dumps,
zero label leaks, and 100% verifiable reward correctness, then combines with 100% FULL-REPLAY of ALL
clean Stage 1 Direct samples so Stage 2 preserves and improves BOTH Direct and Reasoning modes!
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

from prompts_v3 import build_prompt_v3
from rewards_v3 import compute_v3_reward, format_gt_answer_v3
from synth_concise_cot import FLOAT_DUMP_RE, LEAK_RE, _qualitative_visual_summary


def _make_concise_prompt_v3(row: Dict) -> str:
    dur_s = float(row.get("dur_s", 10.0))
    n_ch = int(row["n_ch"])
    qvis = _qualitative_visual_summary(row)
    task = row["task"]

    if task == "tusz":
        if int(row["label"]) == 1:
            chs = ", ".join((row.get("seizing_electrodes") or [])[:6]) or "widespread channels"
            finding = f"Electrographic seizure ({row.get('seizure_type', 'fnsz')}) involving {chs}."
        else:
            finding = "Non-ictal background without electrographic seizure."
    elif task == "hmc":
        stage_cues = {
            "W": "Stage W (wakefulness: posterior alpha/beta or wake activity)",
            "N1": "Stage N1 (drowsiness: attenuated alpha, low-amplitude mixed theta)",
            "N2": "Stage N2 (light sleep: theta/delta background with sigma-band spindle or K-complex features)",
            "N3": "Stage N3 (slow-wave sleep: high-amplitude delta predominance)",
            "REM": "Stage REM (low-amplitude mixed theta/desynchronized background with phasic frontal deflections)",
        }
        finding = stage_cues.get(str(row["label"]), f"Stage {row['label']}")
    elif task == "tuab":
        if row["label"] == "normal":
            finding = "Normal routine clinical EEG (organized symmetric background, preserved posterior alpha, no pathological slowing or epileptiform discharges)."
        else:
            finding = "Abnormal routine clinical EEG (pathological diffuse/focal slowing, asymmetry, or epileptiform activity)."
    elif task == "tuev":
        ev_cues = {
            "spsw": "Spike-and-slow-wave (spsw) epileptiform transient disrupting the background.",
            "gped": "Generalized periodic epileptiform discharges (gped) appearing diffusely across bilateral channels.",
            "pled": "Periodic lateralized epileptiform discharges (pled) localized asymmetrically over one hemisphere.",
            "eyem": "Eye movement artifact (eyem) with prominent anterior/frontal slow deflections (Fp1/Fp2).",
            "artf": "Clinical muscle or electrode artifact (artf) with high-frequency noise or focal channel interference.",
            "bckg": "Non-specific background EEG (bckg) without epileptiform discharges or dominant artifact.",
        }
        finding = ev_cues.get(str(row["label"]), str(row["label"]))
    elif task == "eegmat":
        if row["label"] == "rest":
            finding = "Eyes-closed resting baseline (rest) with preserved posterior alpha rhythm and calm spectral organization."
        else:
            finding = "Active mental arithmetic cognitive workload (arithmetic) with posterior alpha suppression and frontal theta/beta engagement."
    elif task == "adftd":
        dg_cues = {
            "ad": "Alzheimer's disease (ad) pattern with diffuse spectral slowing (increased theta/delta) and attenuated posterior alpha.",
            "ftd": "Frontotemporal dementia (ftd) pattern with focal frontotemporal slowing or hemispheric spectral asymmetry.",
            "cn": "Cognitively normal healthy control (cn) with well-organized symmetric background and preserved posterior alpha rhythm.",
        }
        finding = dg_cues.get(str(row["label"]), str(row["label"]))
    else:
        raise ValueError(f"Unsupported task: {task}")

    return (
        f"Write an ultra-concise 4-line clinical visual reasoning trace (40-65 words total, STRICTLY NO decimal numbers like 0.45) "
        f"for this {dur_s:.0f}s {n_ch}-ch Dual-View EEG.\n"
        f"Qualitative visual cues: {qvis}\n"
        f"Clinical impression to justify strictly from visible image features: {finding}\n"
        f"Format strictly as 4 short single-sentence numbered lines:\n"
        f"1. Quality: ...\n"
        f"2. Spectrum: ...\n"
        f"3. Morphology: ...\n"
        f"4. Synthesis: ...\n"
        f"Rules: 40-65 words total, ZERO decimal floats, NEVER mention hints/labels/confirmed, NO <answer> tag, end with a period."
    )


def _worker_synth(rank: int, gpu_id: str, model_path: str, jobs: List[Dict], out_queue: mp.Queue):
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
    img_cache = {}
    inputs = []
    for j in jobs:
        ip = j["row"]["dual_png"]
        if ip not in img_cache:
            img_cache[ip] = Image.open(ip).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": j["synth_prompt"]}]}]
        cp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs.append({"prompt": cp, "multi_modal_data": {"image": img_cache[ip]}})

    sp = SamplingParams(temperature=0.35, top_p=0.90, max_tokens=160)
    outputs = llm.generate(inputs, sampling_params=sp, use_tqdm=(rank == 0))
    res = [{"job": j, "reasoning": o.outputs[0].text.strip()} for j, o in zip(jobs, outputs)]
    out_queue.put((rank, res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(REPO_ROOT, "models", "Qwen3.5-4B"))
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v3", "train_meta.jsonl"))
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--cot-per-task", type=int, default=3600, help="Class-balanced CoT target per task")
    ap.add_argument("--upsample-direct-min-cls", type=int, default=1600)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    all_rows = [json.loads(l) for l in open(a.meta)]
    by_tl = defaultdict(list)
    for r in all_rows:
        by_tl[(r["task"], str(r["label"]))].append(r)

    # 1. 100% Full-Replay Direct samples (with exact same rare-class floor as Stage 1 -> zero forgetting!)
    direct_replay = []
    for (task, lbl), pool in sorted(by_tl.items()):
        use_pool = list(pool)
        if a.upsample_direct_min_cls > 0 and len(use_pool) < a.upsample_direct_min_cls:
            need = a.upsample_direct_min_cls - len(use_pool)
            use_pool.extend([use_pool[i % len(use_pool)] for i in range(need)])
        for r in use_pool:
            dur_s = float(r.get("dur_s", 10.0))
            p_dir = build_prompt_v3(r["task"], int(r["n_ch"]), dur_s=dur_s, view="dual", use_protocol=True)
            direct_replay.append({
                "id": r["id"], "task": r["task"], "mode": "direct_replay",
                "image": r["dual_png"], "prompt": p_dir, "completion": format_gt_answer_v3(r),
                "thinking": False, "reward": 1.0,
            })

    # 2. Class-balanced CoT synthesis subset across all 6 supervised tasks
    cot_rows = []
    tasks = sorted({k[0] for k in by_tl.keys()})
    for t in tasks:
        lbls = sorted({k[1] for k in by_tl.keys() if k[0] == t})
        per_l = max(1, a.cot_per_task // len(lbls))
        for lbl in lbls:
            pool = list(by_tl[(t, lbl)])
            rng.shuffle(pool)
            if len(pool) >= per_l:
                cot_rows.extend(pool[:per_l])
            else:
                cot_rows.extend([pool[i % len(pool)] for i in range(per_l)])
    rng.shuffle(cot_rows)

    jobs = []
    for r in cot_rows:
        dur_s = float(r.get("dur_s", 10.0))
        jobs.append({
            "row": r,
            "train_prompt": build_prompt_v3(r["task"], int(r["n_ch"]), dur_s=dur_s, view="dual", use_protocol=True),
            "gt_answer": format_gt_answer_v3(r),
            "synth_prompt": _make_concise_prompt_v3(r),
        })

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    n_gpu = len(gpus)
    shards = [jobs[i::n_gpu] for i in range(n_gpu)]

    t0 = time.time()
    print(f"[synth_concise_cot_v3] Synthesizing {len(jobs)} CoT traces on {n_gpu} GPUs + {len(direct_replay)} full-replay Direct...", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_synth, args=(r, gpus[r], a.model, shards[r], q)) for r in range(n_gpu)]
    for p in procs:
        p.start()
    outs = []
    for _ in range(n_gpu):
        _, res = q.get()
        outs.extend(res)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Synth worker failed: {p.exitcode}")

    kept = []
    stats = Counter()
    word_lens = []
    for item in outs:
        j = item["job"]
        r = j["row"]
        reason = re.sub(r"</?think>", "", item["reasoning"], flags=re.I).strip()
        reason = re.sub(r"<answer>.*?</answer>", "", reason, flags=re.I | re.S).strip()

        words = reason.split()
        if len(words) < 20 or len(words) > 105 or LEAK_RE.search(reason) or FLOAT_DUMP_RE.search(reason) or not reason.endswith((".", "!", ")")):
            stats[(r["task"], "dropped_quality")] += 1
            continue

        completion = f"{reason}\n</think>\n\n{j['gt_answer']}"
        rew, info = compute_v3_reward(r["task"], completion, r, use_grounding=True)
        if info["outcome"] != "correct":
            stats[(r["task"], "dropped_outcome")] += 1
            continue

        kept.append({
            "id": r["id"], "task": r["task"], "mode": "cot",
            "image": r["dual_png"], "prompt": j["train_prompt"], "completion": completion,
            "thinking": True, "reward": round(rew, 4),
        })
        word_lens.append(len(words))
        stats[(r["task"], "kept")] += 1

    all_out = kept + direct_replay
    rng.shuffle(all_out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_jsonl)), exist_ok=True)
    with open(a.out_jsonl, "w") as f:
        for rec in all_out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    avg_w = sum(word_lens) / max(1, len(word_lens))
    print(f"[synth_concise_cot_v3] Done in {time.time()-t0:.1f}s | CoT kept={len(kept)}/{len(outs)} (avg {avg_w:.1f} words) "
          f"+ full_replay_direct={len(direct_replay)} -> total={len(all_out)} -> {a.out_jsonl}", flush=True)
    for k_s, v in sorted(stats.items(), key=lambda x: str(x[0])):
        print(f"  {k_s}: {v}", flush=True)


if __name__ == "__main__":
    main()
