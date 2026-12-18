"""Zero-API Concise Qualitative Visual-Anchor CoT Synthesizer for VeriEEG v4 (All 6 Supervised Corpora).

Upgrades over v3:
  - Anchors visual CoT cues explicitly to the v4 sub-panels (anterior vs posterior STFTs, PSD PAF, F-theta/P-alpha,
    sigma spindles, cross-channel synchrony, DAR F/P gradient).
  - Enforces strict `compute_v4_reward` (including Polarity Consistency Gate -> 0% contradictory training CoTs!).
  - Balances TUSZ seizure subtypes (`fnsz, gnsz, cpsz, absz, tcsz`) in CoT synthesis AND combines with 100%
    Full-Replay of ALL clean Stage 1 Direct samples (including subtype-balanced TUSZ parity).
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v4"))

from prompts_v4 import build_prompt_v4
from rewards_v3 import format_gt_answer_v3
from rewards_v4 import compute_v4_reward
from synth_concise_cot import FLOAT_DUMP_RE, LEAK_RE, _qualitative_visual_summary


def _qualitative_v4_summary(row: Dict) -> str:
    base = _qualitative_visual_summary(row)
    parts = [base]
    paf = float(row.get("paf_hz", 9.0))
    if paf >= 8.5:
        parts.append("posterior PSD shows preserved alpha peak frequency")
    else:
        parts.append("posterior PSD shows slowed peak frequency below alpha range")

    df, dp = float(row.get("dar_front", 1.0)), float(row.get("dar_post", 1.0))
    if df > dp * 1.35:
        parts.append("anterior slowing exceeds posterior slowing")
    elif dp > df * 1.35:
        parts.append("posterior slowing exceeds anterior slowing")

    sync = float(row.get("mean_sync", 0.3))
    if sync >= 0.45:
        parts.append("high cross-channel synchrony")
    elif sync <= 0.22:
        parts.append("low cross-channel synchrony")
    return "; ".join(parts)


def _make_concise_prompt_v4(row: Dict) -> str:
    dur_s = float(row.get("dur_s", 10.0))
    n_ch = int(row["n_ch"])
    qvis = _qualitative_v4_summary(row)
    task = row["task"]

    if task == "tusz":
        if int(row["label"]) == 1:
            chs = ", ".join((row.get("seizing_electrodes") or [])[:6]) or "widespread channels"
            stype = row.get("seizure_type", "fnsz")
            finding = f"Electrographic seizure ({stype}) involving {chs}."
        else:
            finding = "Non-ictal background without electrographic seizure."
    elif task == "hmc":
        stage_cues = {
            "W": "Stage W (wakefulness: preserved posterior alpha peak or wake beta/muscle activity)",
            "N1": "Stage N1 (drowsiness: attenuated posterior alpha, low-amplitude mixed theta)",
            "N2": "Stage N2 (light sleep: theta/delta background with sigma-band spindle bursts or K-complexes)",
            "N3": "Stage N3 (slow-wave sleep: high-amplitude delta predominance with elevated DAR)",
            "REM": "Stage REM (low-amplitude desynchronized mixed theta background without spindles or high-voltage delta)",
        }
        finding = stage_cues.get(str(row["label"]), f"Stage {row['label']}")
    elif task == "tuab":
        if row["label"] == "normal":
            finding = "Normal routine clinical EEG (organized symmetric background, preserved posterior alpha peak, no pathological slowing or epileptiform discharges)."
        else:
            finding = "Abnormal routine clinical EEG (pathological diffuse/focal slowing, slowed posterior peak, asymmetry, or epileptiform activity)."
    elif task == "tuev":
        ev_cues = {
            "spsw": "Spike-and-slow-wave (spsw) epileptiform transient disrupting the background.",
            "gped": "Generalized periodic epileptiform discharges (gped) appearing diffusely with high bilateral synchrony.",
            "pled": "Periodic lateralized epileptiform discharges (pled) localized asymmetrically over one hemisphere.",
            "eyem": "Eye movement artifact (eyem) with prominent anterior/frontal slow deflections (Fp1/Fp2).",
            "artf": "Clinical muscle or electrode artifact (artf) with high-frequency noise or focal channel interference.",
            "bckg": "Non-specific background EEG (bckg) without epileptiform discharges or dominant artifact.",
        }
        finding = ev_cues.get(str(row["label"]), str(row["label"]))
    elif task == "eegmat":
        if row["label"] == "rest":
            finding = "Eyes-closed resting baseline (rest) with prominent posterior alpha peak on PSD and calm anterior spectrum."
        else:
            finding = "Active mental arithmetic cognitive workload (arithmetic) with posterior alpha suppression and frontal theta/beta engagement."
    elif task == "adftd":
        dg_cues = {
            "ad": "Alzheimer's disease (ad) pattern with diffuse spectral slowing, attenuated posterior alpha, and slowed posterior peak frequency.",
            "ftd": "Frontotemporal dementia (ftd) pattern with prominent anterior/frontotemporal slowing exceeding posterior slowing or focal asymmetry.",
            "cn": "Cognitively normal healthy control (cn) with organized symmetric background and preserved posterior alpha peak.",
        }
        finding = dg_cues.get(str(row["label"]), str(row["label"]))
    else:
        raise ValueError(f"Unsupported task: {task}")

    return (
        f"Write an ultra-concise 4-line clinical visual reasoning trace (40-65 words total, STRICTLY NO decimal numbers like 0.45) "
        f"for this {dur_s:.0f}s {n_ch}-ch clinical multi-view EEG panel.\n"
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
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v4", "train_meta.jsonl"))
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--cot-per-task", type=int, default=3600)
    ap.add_argument("--upsample-direct-min-cls", type=int, default=1600)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    all_rows = [json.loads(l) for l in open(a.meta)]
    by_tl = defaultdict(list)
    for r in all_rows:
        by_tl[(r["task"], str(r["label"]))].append(r)

    jobs = []
    tasks = sorted({r["task"] for r in all_rows})
    for task in tasks:
        if task == "tusz":
            # Balance TUSZ positive across seizure subtypes so absz/tcsz are well represented in CoT!
            neg_pool = list(by_tl[("tusz", "0")])
            rng.shuffle(neg_pool)
            half = a.cot_per_task // 2
            chosen_neg = neg_pool[:half]
            by_st = defaultdict(list)
            for r in by_tl[("tusz", "1")]:
                by_st[str(r.get("seizure_type") or "fnsz")].append(r)
            chosen_pos = []
            # Allocate generous quotas to rare subtypes while keeping realistic coverage
            st_quotas = {"fnsz": 620, "gnsz": 460, "cpsz": 400, "tcsz": 216, "absz": 104}
            for st, qn in st_quotas.items():
                pl = list(by_st.get(st, []))
                if not pl:
                    continue
                rng.shuffle(pl)
                chosen_pos.extend([pl[i % len(pl)] for i in range(qn)])
            for r in chosen_pos + chosen_neg:
                jobs.append({"row": r, "synth_prompt": _make_concise_prompt_v4(r)})
            continue

        lbls = sorted({lbl for (t, lbl) in by_tl if t == task})
        per_cls = max(1, a.cot_per_task // len(lbls))
        for lbl in lbls:
            pool = list(by_tl[(task, lbl)])
            rng.shuffle(pool)
            picked = [pool[i % len(pool)] for i in range(per_cls)] if len(pool) < per_cls else pool[:per_cls]
            for r in picked:
                jobs.append({"row": r, "synth_prompt": _make_concise_prompt_v4(r)})
    rng.shuffle(jobs)

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    n_gpu = len(gpus)
    shards = [jobs[i::n_gpu] for i in range(n_gpu)]

    t0 = time.time()
    print(f"[synth_cot_v4] Synthesizing {len(jobs)} concise qualitative CoTs across {n_gpu} GPUs...", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_synth, args=(r, gpus[r], a.model, shards[r], q)) for r in range(n_gpu)]
    for p in procs:
        p.start()
    raw_outs = []
    for _ in range(n_gpu):
        _, res = q.get()
        raw_outs.extend(res)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Synth worker failed: {p.exitcode}")

    cot_records = []
    stats = Counter()
    by_task_kept = Counter()
    for item in raw_outs:
        r = item["job"]["row"]
        th = item["reasoning"]
        if not th:
            stats["empty"] += 1
            continue
        th = th.split("</think>")[0].split("<answer>")[0].strip()
        words = th.split()
        if len(words) < 22 or len(words) > 95:
            stats["bad_len"] += 1
            continue
        if FLOAT_DUMP_RE.search(th):
            stats["float_dump"] += 1
            continue
        if LEAK_RE.search(th):
            stats["leak"] += 1
            continue
        ans = format_gt_answer_v3(r)
        comp = f"{th}\n</think>\n\n{ans}"
        rew, info = compute_v4_reward(r["task"], comp, r, use_grounding=True)
        if rew < 0.80:
            stats[f"low_rew_{info.get('outcome', 'x')}"] += 1
            continue

        prompt = build_prompt_v4(r["task"], int(r["n_ch"]), dur_s=float(r.get("dur_s", 10.0)), use_protocol=True)
        cot_records.append({
            "id": r["id"], "task": r["task"], "image": r["dual_png"],
            "prompt": prompt, "completion": comp, "thinking": True,
            "reward": round(float(rew), 4), "n_words": len(words),
        })
        stats["kept_cot"] += 1
        by_task_kept[r["task"]] += 1

    # 100% FULL-REPLAY of ALL clean Stage 1 Direct samples (+ rare TUEV floor + rare TUSZ subtype parity)
    direct_records = []
    for (task, lbl), pool in sorted(by_tl.items()):
        extra = [pool[i % len(pool)] for i in range(a.upsample_direct_min_cls - len(pool))] if len(pool) < a.upsample_direct_min_cls else []
        for r in list(pool) + extra:
            prompt = build_prompt_v4(r["task"], int(r["n_ch"]), dur_s=float(r.get("dur_s", 10.0)), use_protocol=True)
            direct_records.append({
                "id": r["id"], "task": r["task"], "image": r["dual_png"],
                "prompt": prompt, "completion": format_gt_answer_v3(r), "thinking": False,
            })

    tusz_pos = by_tl.get(("tusz", "1"), [])
    tusz_neg = list(by_tl.get(("tusz", "0"), []))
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
            for r in extra_pos + extra_neg:
                prompt = build_prompt_v4(r["task"], int(r["n_ch"]), dur_s=float(r.get("dur_s", 10.0)), use_protocol=True)
                direct_records.append({
                    "id": r["id"], "task": r["task"], "image": r["dual_png"],
                    "prompt": prompt, "completion": format_gt_answer_v3(r), "thinking": False,
                })

    all_out = cot_records + direct_records
    rng.shuffle(all_out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_jsonl)), exist_ok=True)
    with open(a.out_jsonl, "w") as f:
        for rec in all_out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    avg_w = sum(c["n_words"] for c in cot_records) / max(1, len(cot_records))
    print(f"[synth_cot_v4] DONE in {time.time()-t0:.1f}s -> {a.out_jsonl}", flush=True)
    print(f"  CoT kept={len(cot_records)} (avg {avg_w:.1f} words) | Direct full-replay={len(direct_records)} | Total={len(all_out)}", flush=True)
    print(f"  Stats={dict(stats)} | CoT by task={dict(by_task_kept)}", flush=True)


if __name__ == "__main__":
    main()
