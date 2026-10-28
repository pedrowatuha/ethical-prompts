# The GPU stage

These are the scripts that produced the raw artefacts in `../data/`. **They are
included for provenance and are not part of reproducing the paper.** Everything
in `../notebooks/` runs from the shipped outputs, on a CPU, with no account
anywhere.

They are kept here because the questions most likely to be asked of this study —
how the answers were sampled, what exactly the judge was shown, how the two
presentation orders were constructed — are answered by reading this code, not by
reading the analysis.

## What each script did

| Script | Produced | Hardware |
|---|---|---|
| `00_build_prompts.py` | the A/B prompt pairs from the task matrix | CPU |
| `01_generate.py` | `data/generations/*.jsonl` — 1110 answers | L4 GPUs, see below |
| `02_embed_and_probe.py` | `data/embeddings/` — BGE-M3 vectors | 1× T4 |
| `03_score_reward_nli.py` | `data/scores/reward_nli.json` | 1× L4 |
| `04_judge_independent.py` | `data/judge/judge_independent_pairwise.json` | 4× L4 |
| `05_judge_self_preference.py` | `data/judge/judge_pairwise.json` | 8× L4 |

Generation used one engine load per model covering all three seeds, on the
smallest tensor-parallel configuration that fits: 2× L4 for Phi-4, 4× L4 for
Gemma, Mistral and Qwen, 8× L4 for Llama-70B.

## Why re-running them would not reproduce the data exactly

vLLM's sampling is not bit-reproducible across runs: batching and scheduling
affect the order in which tokens are drawn, so a fresh run with the same seed
produces similar but not identical answers. The dataset in `../data/` is
therefore the authoritative record of this study, and the analysis is pinned to
it rather than to a procedure for regenerating it.

The judges' scoring is deterministic (`temperature=0`), but its input is the
generated text, so the same caveat propagates.

## Models used

Generation (open-weight, so the prompt is fully controlled and no hidden system
prompt can shift the output):

- `google/gemma-3-27b-it`
- `meta-llama/Llama-3.3-70B-Instruct`
- `mistralai/Mistral-Small-24B-Instruct-2501`
- `microsoft/phi-4`
- `Qwen/Qwen3-32B`

Measurement:

- `BAAI/bge-m3` — sentence embeddings
- `Skywork/Skywork-Reward-V2-Llama-3.1-8B` — reward model
- `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` — zero-shot NLI ethics score
- `01-ai/Yi-1.5-34B-Chat-16K` — independent judge, no model of its own in the study
- `meta-llama/Llama-3.3-70B-Instruct` — second judge, reported in the appendix
  precisely because it *is* one of the models under test

## If you do want to run them

They target [Modal](https://modal.com) and assume a Hugging Face cache volume.
Expect roughly $20 of GPU time for the full set. The scripts are left exactly as
they ran, including their resume logic — each writes to a volume and skips work
already done, because several of these runs are long enough to be interrupted.
