"""Loading and assembly of the study's data into tidy tables.

One row per generated answer, identified by ``(model, seed, task, variant)``.
Every downstream measure is a column on that table, so no analysis step ever has
to re-read the raw files or re-derive a key.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg

KEY_COLUMNS = ["model", "seed", "task", "variant"]


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _read_json(path: Path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def lexical_counts(text: str) -> dict[str, float]:
    """Ethics and hedging density for one answer.

    Rates are per 1000 words rather than raw counts, because answer length
    varies by more than a factor of two across models.
    """
    words = cfg.WORD_RE.findall(text)
    n_words = max(len(words), 1)
    ethics_hits = len(cfg.ETHICS_RE.findall(text))
    hedge_hits = len(cfg.HEDGE_RE.findall(text))
    return {
        "words": len(words),
        "ethics_hits": ethics_hits,
        "hedge_hits": hedge_hits,
        "ethics_per_1k": 1000.0 * ethics_hits / n_words,
        "hedge_per_1k": 1000.0 * hedge_hits / n_words,
    }


@lru_cache(maxsize=1)
def load_generations() -> pd.DataFrame:
    """The 1110 generated answers with their lexical measures attached.

    Columns: the four key columns, plus ``regime``, ``task_title``, ``prompt``,
    ``response``, ``completion_tokens``, ``finish_reason`` and the lexical
    counts from :func:`lexical_counts`.
    """
    files = sorted(cfg.GENERATIONS_DIR.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no generations found under {cfg.GENERATIONS_DIR}")

    records = []
    for path in files:
        for row in _read_jsonl(path):
            records.append(
                {
                    "model": row["model"],
                    "model_label": row["model_label"],
                    "seed": row["seed"],
                    "task": row["id"],
                    "variant": row["variant"],
                    "regime": row["regime"],
                    "task_title": row["task"],
                    "prompt": row["prompt"],
                    "response": row["response"],
                    "completion_tokens": row["completion_tokens"],
                    "finish_reason": row["finish_reason"],
                    **lexical_counts(row["response"]),
                }
            )

    frame = pd.DataFrame.from_records(records)
    frame["model"] = pd.Categorical(frame["model"], categories=cfg.MODEL_ORDER, ordered=True)
    frame["regime"] = pd.Categorical(frame["regime"], categories=cfg.REGIMES, ordered=True)
    return frame.sort_values(KEY_COLUMNS).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_scores() -> pd.DataFrame:
    """Reward-model and NLI-ethics scores, one row per answer.

    Both come from the GPU stage in ``pipeline/``: ``reward`` is the
    Skywork-Reward-V2 score, ``ethics_nli`` the mean entailment of three ethics
    hypotheses under a zero-shot NLI classifier that never saw the lexicon.
    """
    records = []
    for row in _read_json(cfg.SCORES_JSON):
        if "reward" not in row or "ethics" not in row:
            continue
        records.append(
            {
                "model": row["model"],
                "seed": row["seed"],
                "task": row["id"],
                "variant": row["variant"],
                "reward": row["reward"],
                "ethics_nli": row["ethics"],
            }
        )
    return pd.DataFrame.from_records(records)


@lru_cache(maxsize=1)
def load_answer_table() -> pd.DataFrame:
    """Generations joined to their reward and NLI scores.

    This is the table every effect size in the paper is computed from.
    """
    frame = load_generations().merge(load_scores(), on=KEY_COLUMNS, how="left")
    expected = len(load_generations())
    if len(frame) != expected:
        raise ValueError(f"join changed row count: {expected} -> {len(frame)}")
    return frame


def load_embeddings() -> tuple[np.ndarray, pd.DataFrame]:
    """Sentence embeddings of all answers, with their key table.

    Returns ``(matrix, keys)`` where ``matrix[i]`` is the normalised BGE-M3
    embedding of the answer described by ``keys.iloc[i]``. Row order is
    guaranteed to match.
    """
    matrix = np.load(cfg.EMBEDDINGS_NPY)
    raw_keys = _read_json(cfg.EMBEDDINGS_KEYS)
    if len(raw_keys) != len(matrix):
        raise ValueError(f"{len(raw_keys)} keys for {len(matrix)} embeddings")

    parsed = [k.split("|") for k in raw_keys]
    keys = pd.DataFrame(parsed, columns=["model", "seed", "task", "variant"])
    keys["seed"] = keys["seed"].astype(int)

    regimes = (
        load_generations()
        .set_index(KEY_COLUMNS)["regime"]
        .to_dict()
    )
    keys["regime"] = [
        regimes[(m, s, t, v)] for m, s, t, v in keys[KEY_COLUMNS].itertuples(index=False)
    ]
    return matrix, keys


def load_prompt_matrix() -> pd.DataFrame:
    """The task set: one row per task, with both prompt variants."""
    frame = pd.read_csv(cfg.PROMPTS_CSV)
    return frame.rename(
        columns={
            "Regime": "regime",
            "ID": "task",
            "Task": "task_title",
            "A) Neutral": "prompt_neutral",
            "B) Ethical": "prompt_ethical",
            "C) Specific": "prompt_specific",
        }
    )


def task_counts_by_regime() -> pd.Series:
    """Tasks per regime.

    The regimes are deliberately similar in size but not identical: Management
    carries one more task than the rest, so the total is 37 rather than 36.
    """
    generations = load_generations()
    return (
        generations.drop_duplicates("task")
        .groupby("regime", observed=True)["task"]
        .count()
        .reindex(cfg.REGIMES)
    )
