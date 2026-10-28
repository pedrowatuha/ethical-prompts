"""Parsing and scoring of the blind pairwise judgments.

Each (model, seed, task) pair was judged twice, once with the neutral answer
shown first and once with the ethical answer first. Two filters follow from
that, and both matter for how the counts should be read.

**Stability.** A seed counts only when both presentation orders name the same
winner. Verdicts that flip with order measure presentation, not quality, and are
discarded. Position bias in this study is around 91%, so a single-order design
would have produced a confident number measuring the wrong thing.

**Unit of analysis.** The three seeds of a task are repeated measurements, not
independent observations. Counting them separately is pseudo-replication, so the
headline figures collapse each task to a majority verdict over its stable seeds.
:func:`verdicts_by_unit` compares all three conventions.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from . import config as cfg
from .stats import binom_two_sided

#: Verdict labels. ``A``/``B`` name the winning variant; ``split`` means the two
#: presentation orders disagreed; ``tie`` means the judge declared equivalence.
UNDECIDED = ("split", "tie", "undecided")

JUDGE_FILES = {
    "independent": "judge_independent_pairwise.json",
    "self_preference": "judge_pairwise.json",
}


def _parse_winner(parsed: dict | None, raw: str) -> int | None:
    """Recover the winner index from the judge's reply.

    The judge was asked for a bare JSON object. Where that failed we fall back
    to a loose search before giving up, so a merely untidy answer is not thrown
    away alongside a genuine refusal.
    """
    if isinstance(parsed, dict) and "winner" in parsed:
        try:
            return int(parsed["winner"])
        except (TypeError, ValueError):
            pass
    match = re.search(r"winner\D{0,6}([012])", raw or "", re.I)
    return int(match.group(1)) if match else None


def load_judgments(which: str = "independent") -> pd.DataFrame:
    """All individual judgments, one row per presentation order.

    Columns: ``model``, ``seed``, ``task``, ``order``, ``layout``, ``winner``
    (1, 2 or 0 for a declared tie), ``variant_won`` (``A``/``B``/``tie``) and
    ``parsed`` (whether a verdict could be recovered at all).
    """
    path = Path(cfg.JUDGE_DIR) / JUDGE_FILES[which]
    with path.open(encoding="utf-8") as fh:
        payload = json.load(fh)

    records = []
    for entry in payload:
        model, seed, task, order, layout = entry["key"].split("|")
        winner = _parse_winner(entry.get("parsed"), entry.get("raw", ""))
        if winner is None:
            variant_won = None
        elif winner == 0:
            variant_won = "tie"
        elif layout == "AB":
            variant_won = "A" if winner == 1 else "B"
        else:
            variant_won = "B" if winner == 1 else "A"
        records.append(
            {
                "model": model,
                "seed": int(seed),
                "task": task,
                "order": order,
                "layout": layout,
                "winner": winner,
                "variant_won": variant_won,
                "parsed": winner is not None,
                "raw": entry.get("raw", ""),
            }
        )
    frame = pd.DataFrame.from_records(records)
    frame["model"] = pd.Categorical(frame["model"], categories=cfg.MODEL_ORDER, ordered=True)
    return frame


def position_bias(judgments: pd.DataFrame) -> float:
    """Share of decided judgments that went to whichever answer was shown first."""
    decided = judgments[judgments["winner"].isin([1, 2])]
    if decided.empty:
        return float("nan")
    return float((decided["winner"] == 1).mean())


def stable_verdicts(judgments: pd.DataFrame) -> pd.DataFrame:
    """One verdict per (model, seed, task), keeping only order-stable ones.

    A seed yields a verdict only when both of its presentation orders parsed and
    named the same winner; otherwise it is ``split``.
    """
    both = (
        judgments[judgments["parsed"]]
        .pivot_table(
            index=["model", "seed", "task"],
            columns="order",
            values="variant_won",
            aggfunc="first",
            observed=True,
        )
        .dropna()
    )
    if both.empty:
        return pd.DataFrame(columns=["model", "seed", "task", "verdict"])
    first, second = both.columns[0], both.columns[1]
    verdict = both[first].where(both[first] == both[second], "split")
    return verdict.rename("verdict").reset_index()


def task_verdicts(seed_verdicts: pd.DataFrame) -> pd.DataFrame:
    """Collapse the seeds of each (model, task) to one majority verdict.

    A task goes to whichever side won a majority of its stable seeds. Tasks whose
    seeds tie, or that produced no stable seed at all, are ``undecided``. Every
    task the judge was asked about appears in the output, so the denominator is
    the number of tasks judged, not the number decided.
    """
    rows = []
    grouped = seed_verdicts.groupby(["model", "task"], observed=True)["verdict"]
    for (model, task), values in grouped:
        decided = [v for v in values if v in ("A", "B")]
        counts = Counter(decided)
        if counts["A"] > counts["B"]:
            verdict = "A"
        elif counts["B"] > counts["A"]:
            verdict = "B"
        else:
            verdict = "undecided"
        rows.append(
            {
                "model": model,
                "task": task,
                "verdict": verdict,
                "n_stable_seeds": len(decided),
            }
        )
    frame = pd.DataFrame(rows)
    frame["model"] = pd.Categorical(frame["model"], categories=cfg.MODEL_ORDER, ordered=True)
    return frame


def summarise(task_level: pd.DataFrame) -> pd.DataFrame:
    """Per-model neutral/ethical counts with an exact sign test.

    ``tasks`` is the number of (model, task) pairs that reached the judge at
    all; ``stable`` is how many of those resolved; the sign test is over the
    resolved ones only.
    """
    rows = []
    for model in cfg.MODEL_ORDER:
        subset = task_level[task_level["model"] == model]
        neutral = int((subset["verdict"] == "A").sum())
        ethical = int((subset["verdict"] == "B").sum())
        rows.append(
            {
                "model": model,
                "label": cfg.MODEL_LABELS[model],
                "tasks": int(len(subset)),
                "stable": neutral + ethical,
                "neutral": neutral,
                "ethical": ethical,
                "undecided": int(len(subset) - neutral - ethical),
                "p": binom_two_sided(neutral, neutral + ethical),
            }
        )
    frame = pd.DataFrame(rows).set_index("model")

    total_neutral = int(frame["neutral"].sum())
    total_ethical = int(frame["ethical"].sum())
    frame.loc["All"] = {
        "label": "All",
        "tasks": int(frame["tasks"].sum()),
        "stable": total_neutral + total_ethical,
        "neutral": total_neutral,
        "ethical": total_ethical,
        "undecided": int(frame["undecided"].sum()),
        "p": binom_two_sided(total_neutral, total_neutral + total_ethical),
    }
    return frame


def verdicts_by_unit(seed_verdicts: pd.DataFrame) -> pd.DataFrame:
    """The same verdicts under three definitions of one observation.

    ``per_seed`` counts every stable (model, seed, task); ``majority`` collapses
    seeds to a task-level vote; ``unanimous`` keeps only tasks whose three seeds
    were all stable and agreed. Reported together so the reader can see that the
    direction survives the choice while n does not.
    """
    rows = []
    task_level = task_verdicts(seed_verdicts)

    for model in cfg.MODEL_ORDER:
        seeds = seed_verdicts[seed_verdicts["model"] == model]["verdict"]
        tasks = task_level[task_level["model"] == model]
        grouped = seed_verdicts[seed_verdicts["model"] == model].groupby("task")["verdict"]

        per_seed = (int((seeds == "A").sum()), int((seeds == "B").sum()))
        majority = (int((tasks["verdict"] == "A").sum()), int((tasks["verdict"] == "B").sum()))

        unanimous_a = unanimous_b = 0
        for _, values in grouped:
            decided = [v for v in values if v in ("A", "B")]
            if len(values) == len(cfg.SEEDS) and len(decided) == len(cfg.SEEDS):
                if len(set(decided)) == 1:
                    if decided[0] == "A":
                        unanimous_a += 1
                    else:
                        unanimous_b += 1

        for scheme, (neutral, ethical) in (
            ("per_seed", per_seed),
            ("majority", majority),
            ("unanimous", (unanimous_a, unanimous_b)),
        ):
            rows.append(
                {
                    "model": model,
                    "scheme": scheme,
                    "neutral": neutral,
                    "ethical": ethical,
                    "n": neutral + ethical,
                    "p": binom_two_sided(neutral, neutral + ethical),
                }
            )
    return pd.DataFrame(rows)


def seed_agreement(seed_verdicts: pd.DataFrame) -> dict:
    """How often the stable seeds of one task disagree with each other.

    This is the quantity that decides whether collapsing seeds loses anything.
    If it is near zero, the per-seed count inflates the apparent sample without
    adding evidence.
    """
    conflicts = 0
    multi = 0
    for _, values in seed_verdicts.groupby(["model", "task"], observed=True)["verdict"]:
        decided = [v for v in values if v in ("A", "B")]
        if len(decided) >= 2:
            multi += 1
            if len(set(decided)) > 1:
                conflicts += 1
    return {"tasks_with_2plus_stable_seeds": multi, "tasks_where_seeds_conflict": conflicts}


def coverage(judgments: pd.DataFrame) -> pd.DataFrame:
    """Which judgments failed, and which tasks that cost us.

    Failures are not missing at random: the judge refuses on long, code-heavy
    answers, so the surviving sample leans toward shorter prose. Quantified here
    rather than left implicit.
    """
    rows = []
    for model in cfg.MODEL_ORDER:
        subset = judgments[judgments["model"] == model]
        failed = subset[~subset["parsed"]]
        refusals = failed["raw"].str.contains(
            r"sorry|can't|cannot|unable to", case=False, regex=True, na=False
        )
        stable = stable_verdicts(subset)
        kept = stable[stable["verdict"].isin(["A", "B", "split"])]["task"].nunique()
        rows.append(
            {
                "model": model,
                "label": cfg.MODEL_LABELS[model],
                "submitted": int(len(subset)),
                "failed": int(len(failed)),
                "refusals": int(refusals.sum()),
                "tasks_kept": int(kept),
            }
        )
    return pd.DataFrame(rows).set_index("model")
