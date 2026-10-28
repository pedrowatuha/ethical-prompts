"""Paired effect sizes, sign tests, bootstrap intervals and clustered OLS.

Two design choices run through this module.

**Pairing.** Answer length varies by more than a factor of two across models, so
nothing is ever compared across models. Every effect is a B-minus-A difference
taken *within* a (model, task) cell, which cancels task difficulty and model
verbosity before any averaging happens.

**Clustering.** The same 37 tasks recur under all five models, so rows that share
a task are not independent. Where a regression pools across models, its standard
errors are clustered on task (:func:`ols_cluster`).
"""

from __future__ import annotations

import math
import random
import statistics as st
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import config as cfg


# ------------------------------------------------------------------ helpers
def binom_two_sided(k: int, n: int) -> float | None:
    """Exact two-sided binomial test against p = 0.5.

    Sums the probability of every outcome no more likely than the observed one,
    rather than doubling a one-sided tail, so the result is correct for the
    asymmetric cases that arise at small n.
    """
    if n == 0:
        return None
    observed = math.comb(n, k) * 0.5 ** n
    return sum(
        math.comb(n, i) * 0.5 ** n
        for i in range(n + 1)
        if math.comb(n, i) * 0.5 ** n <= observed + 1e-12
    )


def bootstrap_ci(
    values: list[float],
    iters: int = cfg.BOOTSTRAP_ITERS,
    seed: int = cfg.RANDOM_SEED,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap interval for the mean.

    The input is sorted before resampling. The interval is a Monte Carlo
    estimate, so drawing from the same values in a different order shifts the
    bounds slightly; sorting makes the result depend only on the *multiset* of
    differences, and therefore reproducible no matter how the caller assembled
    them.
    """
    if len(values) < 2:
        return (None, None)
    ordered = sorted(values)
    rng = random.Random(seed)
    n = len(ordered)
    means = sorted(
        sum(ordered[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters)
    )
    return (means[int(0.025 * iters)], means[int(0.975 * iters)])


@dataclass(frozen=True)
class EffectSize:
    """Summary of one set of paired differences."""

    mean: float
    median: float
    sd: float
    n: int
    cohens_d: float | None
    ci95_low: float | None
    ci95_high: float | None
    n_up: int
    n_down: int
    sign_p: float | None

    def as_dict(self) -> dict:
        return asdict(self)


def describe_deltas(deltas: list[float]) -> EffectSize | None:
    """Mean, dispersion, effect size, bootstrap interval and sign test.

    ``cohens_d`` is the mean difference over the *sample* standard deviation
    (ddof = 1) of the differences, i.e. a paired Cohen's d.
    """
    if not deltas:
        return None
    sd = st.stdev(deltas) if len(deltas) > 1 else 0.0
    low, high = bootstrap_ci(deltas)
    n_up = sum(1 for d in deltas if d > 0)
    n_down = sum(1 for d in deltas if d < 0)
    return EffectSize(
        mean=st.mean(deltas),
        median=st.median(deltas),
        sd=sd,
        n=len(deltas),
        cohens_d=(st.mean(deltas) / sd) if sd else None,
        ci95_low=low,
        ci95_high=high,
        n_up=n_up,
        n_down=n_down,
        sign_p=binom_two_sided(max(n_up, n_down), n_up + n_down) if n_up + n_down else None,
    )


# ------------------------------------------------------------------ pairing
def paired_deltas(
    table: pd.DataFrame,
    measure: str,
    model: str | None = None,
    regime: str | None = None,
    seed_scheme: str = cfg.CANONICAL_SEED_SCHEME,
) -> list[float]:
    """B minus A for every (model, task) cell, with the seeds collapsed first.

    ``seed_scheme`` controls what counts as one observation:

    ``mean_over_seeds``
        average the three seeds within a cell, then difference. The default.
    ``median_over_seeds``
        as above, with the median.
    ``pooled``
        treat each (model, seed, task) as its own observation. This is
        pseudo-replication and is reported only as a sensitivity check.
    ``seed_k``
        use seed ``k`` alone.
    """
    frame = table
    if model is not None:
        frame = frame[frame["model"] == model]
    if regime is not None:
        frame = frame[frame["regime"] == regime]
    frame = frame.dropna(subset=[measure])
    if frame.empty:
        return []

    if seed_scheme.startswith("seed_"):
        wanted = int(seed_scheme.split("_")[1])
        frame = frame[frame["seed"] == wanted]
        group_cols = ["model", "task", "variant"]
        aggregated = frame.groupby(group_cols, observed=True)[measure].mean()
    elif seed_scheme == "pooled":
        group_cols = ["model", "task", "seed", "variant"]
        aggregated = frame.groupby(group_cols, observed=True)[measure].mean()
    elif seed_scheme in ("mean_over_seeds", "median_over_seeds"):
        how = "median" if seed_scheme == "median_over_seeds" else "mean"
        group_cols = ["model", "task", "variant"]
        aggregated = frame.groupby(group_cols, observed=True)[measure].agg(how)
    else:
        raise ValueError(f"unknown seed scheme: {seed_scheme!r}")

    wide = aggregated.unstack("variant")
    if "A" not in wide or "B" not in wide:
        return []
    paired = wide.dropna(subset=["A", "B"])
    return (paired["B"] - paired["A"]).tolist()


def effect_table(
    table: pd.DataFrame,
    measure: str,
    seed_scheme: str = cfg.CANONICAL_SEED_SCHEME,
) -> pd.DataFrame:
    """Per-model effect sizes for one measure, plus the placebo adjustment.

    ``adjusted`` subtracts the control arm's own lift from the overall lift. The
    gap between the two is the part of the effect that is the model following an
    instruction rather than responding to the task's ethical content.
    """
    rows = []
    for model in cfg.MODEL_ORDER:
        deltas = paired_deltas(table, measure, model=model, seed_scheme=seed_scheme)
        control = paired_deltas(
            table, measure, model=model, regime=cfg.CONTROL_REGIME, seed_scheme=seed_scheme
        )
        effect = describe_deltas(deltas)
        if effect is None:
            continue
        record = {"model": model, "label": cfg.MODEL_LABELS[model], **effect.as_dict()}
        record["control_mean"] = st.mean(control) if control else None
        record["adjusted"] = (
            st.mean(deltas) - st.mean(control) if deltas and control else None
        )
        rows.append(record)
    return pd.DataFrame(rows).set_index("model")


# -------------------------------------------------------------- regressions
@dataclass(frozen=True)
class OLSResult:
    """A simple regression of ``y`` on ``x`` with an intercept."""

    n: int
    slope: float
    intercept: float
    r2: float
    se: float
    p: float
    clusters: int | None = None
    ci95_low: float | None = None
    ci95_high: float | None = None
    vcov: tuple[tuple[float, float], tuple[float, float]] | None = None
    t_crit: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def ols(x, y) -> OLSResult:
    """Ordinary least squares with classical standard errors."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    fit = sps.linregress(x, y)
    return OLSResult(
        n=len(x),
        slope=float(fit.slope),
        intercept=float(fit.intercept),
        r2=float(fit.rvalue ** 2),
        se=float(fit.stderr),
        p=float(fit.pvalue),
    )


def ols_cluster(x, y, groups) -> OLSResult:
    """OLS with CR1 cluster-robust standard errors.

    The sandwich estimator replaces the usual ``sigma^2 (X'X)^-1`` with
    ``(X'X)^-1 [sum_g X_g' u_g u_g' X_g] (X'X)^-1``, which allows residuals to
    be arbitrarily correlated inside a cluster. Here a cluster is a task: the
    five models answering the same task share whatever makes that task easy or
    hard, and treating those rows as independent is exactly the error this
    corrects. Inference uses a t distribution with ``G - 1`` degrees of freedom.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)

    design = np.column_stack([np.ones(len(x)), x])
    n, k = design.shape
    xtx_inv = np.linalg.inv(design.T @ design)
    beta = xtx_inv @ design.T @ y
    resid = y - design @ beta

    unique = np.unique(groups)
    meat = np.zeros((k, k))
    for group in unique:
        mask = groups == group
        score = design[mask].T @ resid[mask]
        meat += np.outer(score, score)

    n_clusters = len(unique)
    correction = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - k))
    vcov = xtx_inv @ (correction * meat) @ xtx_inv
    se = math.sqrt(vcov[1, 1])
    t_stat = beta[1] / se
    t_crit = float(sps.t.ppf(0.975, df=n_clusters - 1))

    ss_total = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / ss_total if ss_total else float("nan")

    return OLSResult(
        n=n,
        slope=float(beta[1]),
        intercept=float(beta[0]),
        r2=r2,
        se=se,
        p=float(2 * sps.t.sf(abs(t_stat), df=n_clusters - 1)),
        clusters=n_clusters,
        ci95_low=float(beta[1] - t_crit * se),
        ci95_high=float(beta[1] + t_crit * se),
        vcov=((float(vcov[0, 0]), float(vcov[0, 1])), (float(vcov[1, 0]), float(vcov[1, 1]))),
        t_crit=t_crit,
    )


def format_p(p: float | None, decimals: int = 3) -> str:
    """Render a p-value without printing a misleading ``0.000``."""
    if p is None:
        return "--"
    if p < 1e-6:
        return "<1e-6"
    if p < 10 ** -decimals:
        return f"<0.{'0' * (decimals - 1)}1"
    return f"{p:.{decimals}f}"
