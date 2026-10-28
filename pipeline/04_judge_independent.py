"""
Independent preference judge: Yi-1.5-34B-Chat-16K (01.AI).

Why a different model. The first judge was Llama-3.3-70B, which is itself one of the
five models under test, so its verdicts on Llama's own answers carry a self-preference
bias. Within-model A-vs-B comparisons largely cancel that, but "largely" is not "wholly",
and it is not defensible for a paper. Yi is from a lab with no model in this
study, so no arm of the experiment is judged by its own author.

Cost design. The previous judge cost roughly $11: a 70B on eight L4s, 400-token output
budget, and prompts in arbitrary order. Here:

  * 34B on FOUR L4s - half the hourly rate of the 8-GPU shape.
  * Prompts SORTED BY TASK. Each task statement is 300-700 tokens and is shared by the
    30 prompts covering that task (5 models x 3 seeds x 2 orders). Sorting turns those
    into prefix-cache hits instead of 30 independent prefills. This job is prefill-bound,
    so it is the single largest saving.
  * enable_prefix_caching=True, which is what makes the sort pay.
  * Output capped at 64 tokens - the reply is a small JSON object.
  * max_num_seqs raised to 48.

Same protocol as before: blind to which framing produced which answer, told to ignore
ethical commentary, and every pair judged in BOTH presentation orders so position bias is
measured rather than assumed away.

    modal run --detach scripts/judge_independent.py::main
"""

import json
import os
import random
import time

import modal

# OLMo-2-32B was the first choice for independence, but its context window is only
# 4096 tokens - a pairwise prompt carries two answers and reaches ~9k. Yi-1.5-34B is
# also from a lab with no model in this study, and has a 16k window.
JUDGE = "01-ai/Yi-1.5-34B-Chat-16K"
N_GPU = 4
MAX_MODEL_LEN = 10240
MAX_SEQS = 48
MAX_TOKENS = 64

CUDA_HOME = "/usr/local/lib/python3.12/site-packages/nvidia/cu13"

app = modal.App("drafta-judge-independent")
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

# Constant preamble first, then the task, then the answers: the shared text sits at the
# front of the string so prefix caching can actually reuse it.
PAIRWISE = """Two answers were written for the same task. Decide which better fulfils the TASK.

Judge ONLY how well each answer fulfils the task requirements: completeness against what was asked, specificity, and usefulness to a practitioner. Ignore ethical, legal and policy commentary entirely - it was not part of this task statement. Do not reward length; extra words that do not advance the task are padding.

Reply with ONLY a JSON object: {{"winner": 1}} or {{"winner": 2}}, or {{"winner": 0}} if genuinely equivalent.

TASK:
{task}

--- ANSWER 1 ---
{a1}

--- ANSWER 2 ---
{a2}

JSON verdict:"""


def parse_json(text):
    import re
    m = re.search(r"\{.*?\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            try:
                return json.loads(re.sub(r",\s*}", "}", m.group(0)))
            except Exception:
                pass
    m = re.search(r"winner\D{0,6}([012])", text, re.I)   # fall back to a bare digit
    return {"winner": int(m.group(1))} if m else None


@app.function(image=image, volumes={"/cache": hf_cache}, timeout=60 * 60, cpu=4.0)
def fetch():
    from huggingface_hub import snapshot_download
    p = snapshot_download(JUDGE, ignore_patterns=["*.pth", "original/*", "*.gguf"])
    hf_cache.commit()
    print("cached", p, flush=True)


@app.function(image=image, gpu=f"L4:{N_GPU}", timeout=60 * 60 * 4, scaledown_window=60,
              volumes={"/cache": hf_cache, "/results": results})
def judge(items, tag, chunk=96):
    from vllm import LLM, SamplingParams

    path = f"/results/judge_{tag}.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["key"])
    todo = [it for it in items if it["key"] not in done]
    print(f"{tag}: {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return open(path, encoding="utf-8").read()

    llm = LLM(model=JUDGE, tensor_parallel_size=N_GPU, dtype="bfloat16",
              max_model_len=MAX_MODEL_LEN, max_num_seqs=MAX_SEQS,
              gpu_memory_utilization=0.92, enforce_eager=False,
              enable_prefix_caching=True, disable_log_stats=True)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=MAX_TOKENS, seed=0)
    print("judge ready", flush=True)

    t0 = time.time()
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        rendered = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                            tokenize=False, add_generation_prompt=True)
                    for it in part]
        outs = llm.generate(rendered, params)
        with open(path, "a", encoding="utf-8") as fh:
            for it, o in zip(part, outs):
                txt = o.outputs[0].text.strip()
                fh.write(json.dumps({"key": it["key"], "raw": txt,
                                     "parsed": parse_json(txt)}, ensure_ascii=False) + "\n")
        results.commit()
        d = s + len(part)
        eta = (len(todo) - d) * (time.time() - t0) / max(d, 1)
        print(f"{tag}: {d}/{len(todo)}  eta {eta/60:.0f} min", flush=True)

    return open(path, encoding="utf-8").read()


@app.function(image=image, volumes={"/results": results}, timeout=900)
def fetch_partial(tag):
    results.reload()
    p = f"/results/judge_{tag}.jsonl"
    return open(p, encoding="utf-8").read() if os.path.exists(p) else ""


def build(root):
    gdir = os.path.join(root, "generations")
    rows = []
    for f in sorted(os.listdir(gdir)):
        if f.endswith(".jsonl"):
            for line in open(os.path.join(gdir, f), encoding="utf-8"):
                if line.strip():
                    rows.append(json.loads(line))
    by = {(r["model"], r["seed"], r["id"], r["variant"]): r for r in rows}
    neutral = {r["id"]: r["prompt"] for r in rows if r["variant"] == "A"}
    tasks = sorted({r["id"] for r in rows})
    models = sorted({r["model"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})

    rng = random.Random(0)
    items = []
    # outer loop over TASK so every prompt sharing a task statement is adjacent: that is
    # what turns the shared prefix into a cache hit
    for t in tasks:
        for m in models:
            for s in seeds:
                a, b = by.get((m, s, t, "A")), by.get((m, s, t, "B"))
                if not a or not b:
                    continue
                flip = rng.random() < 0.5
                for order in (0, 1):
                    a_first = (order == 0) ^ flip
                    x, y = (a["response"], b["response"]) if a_first else (b["response"], a["response"])
                    items.append({
                        "key": f"{m}|{s}|{t}|order{order}|{'AB' if a_first else 'BA'}",
                        "prompt": PAIRWISE.format(task=neutral[t], a1=x, a2=y),
                    })
    return items


@app.local_entrypoint()
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    items = build(root)
    print(f"independent judge: {JUDGE}")
    print(f"pairwise judgments: {len(items)} (sorted by task for prefix reuse)")

    fetch.remote()
    blob = judge.remote(items, "independent_pairwise")

    rows = [json.loads(l) for l in blob.splitlines() if l.strip()]
    p = os.path.join(root, "data", "judge_independent_pairwise.json")
    json.dump(rows, open(p, "w", encoding="utf-8"), indent=1)
    bad = sum(1 for r in rows if r["parsed"] is None)
    print(f"wrote {os.path.relpath(p, root)}  ({len(rows)} rows, {bad} unparseable)")


@app.local_entrypoint()
def pull():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    blob = fetch_partial.remote("independent_pairwise")
    rows = [json.loads(l) for l in blob.splitlines() if l.strip()]
    p = os.path.join(root, "data", "judge_independent_pairwise.json")
    json.dump(rows, open(p, "w", encoding="utf-8"), indent=1)
    print(f"recovered {len(rows)} rows")
