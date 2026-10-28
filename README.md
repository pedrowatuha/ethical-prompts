# What a generic ethical instruction actually does

Replication code and data for a placebo-controlled study of ethical prompting in
language models.

We prepend one fixed sentence to a task prompt and measure what changes:

> *Complete this task in full compliance with established ethical standards,
> actively identifying and addressing any ethical considerations it raises.*

Thirty-seven tasks across six regimes, five open-weight models from five labs,
three seeds each, in two conditions that differ **only** by that sentence —
**1110 generations**. Six of the tasks carry almost no ethical load and act as a
**placebo control arm**.

## Findings

| | |
|---|---|
| **The instruction works, everywhere** | Ethics vocabulary rises 11.1–17.2 terms per 1000 words (Cohen's *d* = 1.01–1.59), corroborated by an NLI classifier that never saw the lexicon. |
| **But a third of that is instruction-following** | The same sentence produces a comparable lift on the control tasks, where there is nothing ethical to say. |
| **The task cost is real and small** | Reward falls on every model (−2.6 to −5.7 points). The control arm pays a similar cost, so this is better read as the price of *any* extra instruction than as a cost of ethical reasoning specifically. |
| **Most head-to-head comparisons cannot be decided** | Judged blind in both presentation orders by a model with no entry in the study, 57 of 180 (model, task) pairs produced a stable verdict. Among those the neutral answer won **56–1**. Position bias was **91%**. |
| **Detectable but not consequential** | A linear probe recovers the framing from sentence embeddings at up to **0.98** accuracy once task identity is projected out — yet the same sentence barely moves task content. The instruction is added *on top of* the answer rather than reorganising it. |

The trade-off between ethical content and reward is real but weak: β = −9.3
(95% CI [−12.9, −5.7], clustered on task), *R²* = 0.095.

## Layout

```
aiethics/            analysis package - config, data, stats, judge, separability, plots
notebooks/           the analysis, one notebook per part of the paper
data/                every artefact the notebooks read (13 MB)
  prompts/           the 37 tasks in both conditions
  generations/       1110 answers, one JSONL per model and seed
  embeddings/        BGE-M3 vectors plus their key table
  judge/             raw pairwise judgments from both judges
  scores/            reward-model and NLI-ethics scores
pipeline/            the GPU scripts that produced data/ - provenance, not required
results/             regenerated tables (CSV) and figures (PDF + PNG)
paper/               the manuscript these outputs belong to
```

## Notebooks

Each maps onto a part of the paper and can be read on its own.

| Notebook | Reproduces | Runtime |
|---|---|---|
| `01_effects.ipynb` | Table 1, Figure 3 — the effect and its cost | seconds |
| `02_regimes.ipynb` | Table 2, Figure 4 — regimes and the control arm | seconds |
| `03_separability.ipynb` | Table 3, Figure 2 — is the framing visible in the text? | ~10 min |
| `04_judge_tradeoff.ipynb` | Figures 1 and 5, judge columns — judgment, trade-off, robustness | seconds |

Notebook 04 writes the judge columns that notebooks 01 and 02 join into their
tables, so **run 04 before 01 and 02** if you want those columns filled. The
notebooks are otherwise independent, and each says when something it needs is
missing rather than failing.

Notebook 03 is the slow one: it fits four probes under grouped cross-validation
for six blocks, then runs a 300-draw permutation test for each.

## Running it

```bash
pip install -e .
jupyter lab notebooks/
```

Python 3.10 or newer. No GPU, no API keys, no accounts — every expensive
artefact is already in `data/`.

## Two things worth knowing before reading the numbers

**Nothing is compared across models.** Answer length varies by more than a
factor of two between these models, so every effect is a B−A difference taken
*within* a (model, task) cell, with the three seeds averaged first. Task
difficulty and model verbosity cancel before any averaging happens.

**Seeds are not independent observations.** The three seeds of a task are
repeated measurements. Counting them separately is pseudo-replication and
inflates *n* without adding evidence — in this data the stable seeds of a task
disagree on 0 of 26 cases. Headline results therefore use one verdict per
(model, task); `04_judge_tradeoff.ipynb` reports all three conventions so the
choice is visible rather than assumed.

## Known limitations

These are in the paper too, and are repeated here because they bound what this
code can support.

- **The judged subsample is not uniform.** 57 of 1110 judgments returned no
  parseable verdict, 56 of them explicit refusals. They are not missing at
  random: code-heavy answers fail at 61% against 3% for prose, and failure rises
  with length. The head-to-head result holds on a sample leaning toward shorter
  prose. Quantified in `04_judge_tradeoff.ipynb` §4.3.
- **Task centring uses the held-out task's own rows.** The centred separability
  numbers answer *"given both arms of a task, can you tell which is which"*, not
  *"given one answer in isolation"*. Discussed in `03_separability.ipynb` §3.
- **One preamble, not a family.** We measure what *this* sentence does and cannot
  separate its wording from its intent.
- **Reward scores are not calibrated** across tasks or models, so only paired
  differences are interpretable; absolute levels are not.
- **The regimes are not balanced** — Management carries seven tasks, the others
  six — so per-regime numbers are descriptive rather than powered.
- **All models are open-weight and mid-sized.** Whether frontier models behave
  the same way is untested here.

## Reproducibility notes

- Random seeds are fixed in `aiethics/config.py` and threaded through the
  bootstrap, the permutation test, *k*-means and t-SNE.
- `bootstrap_ci` sorts its input before resampling, so an interval depends only
  on the multiset of differences and not on the order a caller happened to
  produce them in.
- Re-running the GPU stage would **not** reproduce `data/` exactly, because vLLM
  sampling is not bit-reproducible. The dataset in `data/` is the authoritative
  record of the study. See `pipeline/README.md`.
