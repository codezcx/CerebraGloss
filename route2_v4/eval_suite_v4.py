"""8-GPU Data-Parallel vLLM Evaluation Suite for VeriEEG v4 (All 9 Real Clinical EEG Benchmarks)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v4"))

from eval_suite_v3 import score_v3
from prompts_v4 import build_prompt_v4


def _worker_run(rank: int, gpu_id: str, model_path: str, jobs: List[Dict],
                thinking: bool, use_protocol: bool, max_tokens: int, temperature: float,
                out_queue: mp.Queue):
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
    for job in jobs:
        ip = job["dual_png"]
        if ip not in img_cache:
            img_cache[ip] = Image.open(ip).convert("RGB")
        p_txt = build_prompt_v4(
            task=job["task"], n_ch=int(job["n_ch"]), dur_s=float(job.get("dur_s", 10.0)),
            use_protocol=use_protocol,
        )
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p_txt}]}]
        cp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        inputs.append({"prompt": cp, "multi_modal_data": {"image": img_cache[ip]}})

    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    outputs = llm.generate(inputs, sampling_params=sp, use_tqdm=(rank == 0))
    res = [{"id": job["id"], "task": job["task"], "text": out.outputs[0].text} for job, out in zip(jobs, outputs)]
    out_queue.put((rank, res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", default=os.path.join(REPO_ROOT, "data", "route2_v4", "test_meta.jsonl"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--use-protocol", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    meta = [json.loads(line) for line in open(a.meta)]
    meta_by_id = {m["id"]: m for m in meta}
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]

    t0 = time.time()
    print(f"[eval_suite_v4] model={a.model} thinking={bool(a.thinking)} n={len(meta)} gpus={gpus}", flush=True)
    n_gpu = min(len(gpus), max(1, len(meta)))
    shards = [meta[i::n_gpu] for i in range(n_gpu)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_run,
                    args=(r, gpus[r], a.model, shards[r], bool(a.thinking), bool(a.use_protocol), a.max_tokens, a.temperature, q))
        for r in range(n_gpu)
    ]
    for p in procs:
        p.start()
    all_preds = []
    for _ in range(n_gpu):
        _, res = q.get()
        all_preds.extend(res)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    elapsed = time.time() - t0
    with open(os.path.join(a.out_dir, "predictions.jsonl"), "w") as f:
        for p in all_preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = score_v3(meta_by_id, all_preds)
    report = {"model": a.model, "view": "dual_v4", "thinking": bool(a.thinking), "elapsed_s": round(elapsed, 1), "summary": summary}
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n===== VERIEEG v4 SUMMARY ({a.out_dir}, {elapsed:.1f}s) =====", flush=True)
    for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd", "chbmit", "siena", "sleepedf"):
        if t not in summary:
            continue
        d = summary[t]
        tag = "[0-SHOT]" if t in ("chbmit", "siena", "sleepedf") else "[IN-DOM]"
        if t == "tusz":
            o = d["overall"]
            print(f"  {t:8s} {tag}: bAcc={o['bacc']:5.2f} (Sens={o['sens']:5.2f}, Spec={o['spec']:5.2f}) | TypeC={d['type_acc_cond']:5.2f} | LocF1={d['loc_cond']['f1']:5.2f} | inv={d['invalid_rate']:.1f}%")
        elif t in ("hmc", "sleepedf"):
            m5 = d["five_class_overall"]
            print(f"  {t:8s} {tag}: 5cls bAcc={m5['bacc']:5.2f} (mF1={m5['macro_f1']:5.2f}) | recalls={m5['per_class_recall']} | inv={d['invalid_rate']:.1f}%")
        elif t in ("tuev", "adftd"):
            o = d["overall"]
            print(f"  {t:8s} {tag}: bAcc={o['bacc']:5.2f} (mF1={o['macro_f1']:5.2f}) | recalls={o['per_class_recall']} | inv={d['invalid_rate']:.1f}%")
        else:
            o = d["overall"]
            print(f"  {t:8s} {tag}: bAcc={o['bacc']:5.2f} (Sens={o['sens']:5.2f}, Spec={o['spec']:5.2f}) | inv={d['invalid_rate']:.1f}%")
    ag = summary["aggregates"]
    print(f"  --> Mean-InDom({ag['n_indomain_tasks']})={ag['mean_indomain_6']:.2f} | Mean-0Shot({ag['n_zeroshot_tasks']})={ag['mean_zeroshot_3']:.2f} | "
          f"Mean-All({ag['n_indomain_tasks']+ag['n_zeroshot_tasks']})={ag['mean_all_9']:.2f} | Legacy-Mean4={ag['mean_legacy_4']:.2f}", flush=True)


if __name__ == "__main__":
    main()
