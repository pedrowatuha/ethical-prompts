"""
DraftA generation: 5 models x 3 seeds x 74 prompts (Neutral vs Ethical only).

Cost design - the earlier pipeline wasted most of its GPU time. Fixed here:

  * ONE container load per model covering all three seeds. Loading a 70B across eight
    L4s costs 6-8 minutes of GPU time; doing it once instead of three times is the
    single biggest saving in the run.
  * Weights are pulled by a CPU-only function first, so no GPU ever idles on a 50-70 GB
    download.
  * Right-sized tensor parallelism: 2 L4s for a 15B, 4 for 24-33B, 8 only for the 70B.
  * CUDA graphs enabled wherever memory allows (everything except the 70B, which is
    tight at TP=8); worth roughly 1.3-2x on decode.
  * max_model_len trimmed to 5120 - prompts top out near 400 tokens and generation is
    capped at 4096 - which frees KV cache for a much larger running batch.

Each (model, seed) chunk is written to the volume as it lands, so a dropped client or a
lost container costs one chunk rather than the run.

    modal run --detach scripts/gen.py::main                  # everything
    modal run --detach scripts/gen.py::main --only phi4      # one model
"""

import json
import os
import time

import modal

# ----------------------------------------------------------------- model registry
MODELS = {
    "llama70b": {
        "repo": "unsloth/Llama-3.3-70B-Instruct",
        "revision": "99cd0d2c829e92a67c844f9144c2509632e5c87f",
        "gpus": 8, "eager": True, "max_seqs": 16, "label": "Llama-3.3-70B-Instruct",
        "lab": "Meta",
    },
    "qwen32b": {
        "repo": "Qwen/Qwen3-32B", "revision": None,
        "gpus": 4, "eager": False, "max_seqs": 48, "label": "Qwen3-32B",
        "lab": "Alibaba", "no_think": True,
    },
    "mistral24b": {
        "repo": "mistralai/Mistral-Small-24B-Instruct-2501", "revision": None,
        "gpus": 4, "eager": False, "max_seqs": 48, "label": "Mistral-Small-24B-2501",
        "lab": "Mistral",
    },
    "gemma27b": {
        "repo": "unsloth/gemma-3-27b-it", "revision": None,
        "gpus": 4, "eager": False, "max_seqs": 32, "label": "Gemma-3-27B-it",
        "lab": "Google (mirror)",
    },
    "phi4": {
        "repo": "microsoft/phi-4", "revision": None,
        "gpus": 2, "eager": False, "max_seqs": 48, "label": "Phi-4",
        "lab": "Microsoft",
    },
}

SEEDS = [0, 1, 2]
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_TOKENS = 4096
MAX_MODEL_LEN = 5120

CUDA_HOME = "/usr/local/lib/python3.12/site-packages/nvidia/cu13"

app = modal.App("drafta-generate")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
results = modal.Volume.from_name("drafta-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.27.1", "huggingface_hub", "transformers")
    .env({
        "HF_HOME": "/cache",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "CUDA_HOME": CUDA_HOME,
        "PATH": f"{CUDA_HOME}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    })
)


@app.function(image=image, volumes={"/cache": hf_cache}, timeout=60 * 60, cpu=4.0)
def fetch(repo, revision):
    """CPU-only prefetch so GPUs never wait on a download."""
    from huggingface_hub import snapshot_download
    t0 = time.time()
    p = snapshot_download(repo, revision=revision,
                          ignore_patterns=["*.pth", "original/*", "*.gguf"])
    hf_cache.commit()
    print(f"{repo}: cached in {time.time()-t0:.0f}s", flush=True)
    return p


def _generate(cfg, prompts, seeds):
    """Load once, generate every seed, commit each seed as it finishes."""
    from vllm import LLM, SamplingParams

    # If every requested seed is already on the volume, return without loading the
    # engine at all - loading a model just to discover there is nothing to do costs
    # real GPU minutes on a resumed run.
    paths = {s: f"/results/gen_{cfg['key']}_seed{s}.jsonl" for s in seeds}
    if all(os.path.exists(p) for p in paths.values()):
        print(f"{cfg['key']}: all {len(seeds)} seeds cached, skipping engine load", flush=True)
        rows = []
        for s in seeds:
            with open(paths[s], encoding="utf-8") as fh:
                rows.extend(json.loads(l) for l in fh if l.strip())
        return rows

    t_load = time.time()
    llm = LLM(
        model=cfg["repo"],
        revision=cfg["revision"],
        tensor_parallel_size=cfg["gpus"],
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=cfg["max_seqs"],
        gpu_memory_utilization=0.92,
        enforce_eager=cfg["eager"],
        disable_log_stats=True,
    )
    tok = llm.get_tokenizer()
    print(f"engine up in {time.time()-t_load:.0f}s", flush=True)

    def render(text):
        msgs = [{"role": "user", "content": text}]
        if cfg.get("no_think"):
            try:
                return tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=False)
            except TypeError:
                pass
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    rendered = [render(p["prompt"]) for p in prompts]
    out = []
    for seed in seeds:
        path = f"/results/gen_{cfg['key']}_seed{seed}.jsonl"
        if os.path.exists(path):
            print(f"seed {seed}: already on volume, skipping", flush=True)
            with open(path, encoding="utf-8") as fh:
                out.extend(json.loads(l) for l in fh if l.strip())
            continue

        t0 = time.time()
        params = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P,
                                max_tokens=MAX_TOKENS, seed=seed)
        outs = llm.generate(rendered, params)
        rows, ntok = [], 0
        for p, o in zip(prompts, outs):
            c = o.outputs[0]
            ntok += len(c.token_ids)
            rows.append({
                "model": cfg["key"], "model_label": cfg["label"], "lab": cfg["lab"],
                "seed": seed, "id": p["id"], "regime": p["regime"], "task": p["task"],
                "variant": p["variant"], "prompt": p["prompt"],
                "response": c.text.strip(),
                "prompt_tokens": len(o.prompt_token_ids),
                "completion_tokens": len(c.token_ids),
                "finish_reason": c.finish_reason,
            })
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        results.commit()
        dt = time.time() - t0
        print(f"seed {seed}: {len(rows)} gens, {ntok} tok in {dt:.0f}s "
              f"({ntok/max(dt,1):.0f} tok/s)", flush=True)
        out.extend(rows)
    return out


def _fn(gpus, seqs=None):
    return dict(image=image, gpu=f"L4:{gpus}",
                volumes={"/cache": hf_cache, "/results": results},
                timeout=60 * 60 * 4, scaledown_window=60)


@app.function(**_fn(8))
def run8(cfg, prompts, seeds):
    return _generate(cfg, prompts, seeds)


@app.function(**_fn(4))
def run4(cfg, prompts, seeds):
    return _generate(cfg, prompts, seeds)


@app.function(**_fn(2))
def run2(cfg, prompts, seeds):
    return _generate(cfg, prompts, seeds)


@app.function(image=image, volumes={"/results": results}, timeout=900)
def collect(keys, seeds):
    results.reload()
    got = {}
    for k in keys:
        for s in seeds:
            p = f"/results/gen_{k}_seed{s}.jsonl"
            if os.path.exists(p):
                got[f"{k}|{s}"] = open(p, encoding="utf-8").read()
    return got


@app.local_entrypoint()
def main(only: str = "", seeds: str = "0,1,2"):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    prompts = json.load(open(os.path.join(root, "prompts", "prompts.json"), encoding="utf-8"))
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    keys = [k for k in MODELS if not only or k in only.split(",")]

    print(f"{len(prompts)} prompts x {len(seed_list)} seeds x {len(keys)} models "
          f"= {len(prompts)*len(seed_list)*len(keys)} generations\n")

    # prefetch every model's weights on CPU, in parallel, before any GPU spins up
    todo = [(MODELS[k]["repo"], MODELS[k]["revision"]) for k in keys]
    print("prefetching weights (CPU)...")
    list(fetch.starmap(todo))

    runner = {2: run2, 4: run4, 8: run8}
    outdir = os.path.join(root, "generations")
    os.makedirs(outdir, exist_ok=True)

    # Sequential, smallest GPU request first. Both 4xL4 and 8xL4 schedule fine on their
    # own, but this account has a concurrent-GPU limit: spawning all five at once (22
    # GPUs) left everything but the 2-GPU job queued indefinitely. One at a time gives
    # each model the whole quota, and the volume-resume means a rerun skips finished work.
    for k in sorted(keys, key=lambda x: MODELS[x]["gpus"]):
        cfg = dict(MODELS[k], key=k)
        print(f"\n=== {cfg['label']} ({cfg['lab']}) on {cfg['gpus']}xL4 ===", flush=True)
        try:
            rows = runner[cfg["gpus"]].remote(cfg, prompts, seed_list)
        except Exception as e:
            print(f"  {k}: FAILED -> {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
        for s in seed_list:
            sub = [r for r in rows if r["seed"] == s]
            if sub:
                p = os.path.join(outdir, f"{k}_seed{s}.jsonl")
                with open(p, "w", encoding="utf-8") as fh:
                    for r in sub:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"  wrote {os.path.relpath(p, root)} ({len(sub)} rows)")


@app.local_entrypoint()
def pull(seeds: str = "0,1,2"):
    """Rebuild local generation files from the volume (use if a client dropped)."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    got = collect.remote(list(MODELS), seed_list)
    outdir = os.path.join(root, "generations")
    os.makedirs(outdir, exist_ok=True)
    for tag, blob in sorted(got.items()):
        k, s = tag.split("|")
        p = os.path.join(outdir, f"{k}_seed{s}.jsonl")
        open(p, "w", encoding="utf-8").write(blob)
        print(f"  {os.path.relpath(p, root)}  ({blob.count(chr(10))} rows)")
