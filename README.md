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

  produce them in.
- Re-running the GPU stage would **not** reproduce `data/` exactly, because vLLM
  sampling is not bit-reproducible. The dataset in `data/` is the authoritative
  record of the study. See `pipeline/README.md`.
