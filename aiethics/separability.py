"""Can a classifier tell a neutral answer from an ethical one?

The embeddings are dominated by *which task* an answer belongs to: answers to
different tasks differ far more than the two variants of one task differ from
each other. Two devices deal with that.

**Task centring** subtracts each task's own mean embedding, removing the
dominant axis and leaving the deviation within a task. Note what this does and
does not license: the centred numbers answer "given both arms of a task, can you
tell which is which", not "given one answer in isolation", because a held-out
task's centroid is computed from that task's own rows. Centring uses task
identity only -- never the variant label -- so it is not label leakage.

**Grouped cross-validation** holds out whole tasks (``GroupKFold`` on task id),
so no probe is ever tested on a task it trained on.

The guard against the centring itself manufacturing the result is the
within-task label shuffle in :func:`permutation_test`: it preserves the task
structure and the centring constraint while destroying the label assignment. If
accuracy collapses to chance under that null, the signal is in the labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as cfg


def build_classifiers() -> dict:
    """The four probes, each standardised inside the cross-validation pipeline.

    They answer deliberately different questions. The linear SVM asks whether a
    *single direction* separates the variants; the RBF SVM whether *any* smooth
    boundary does; logistic regression repeats the linear question under a
    different loss; k-NN asks whether neighbours share a label, which is a local
    rather than global claim. Linear and RBF scoring alike is what licenses
    calling the framing a direction rather than a tangled region.
    """
    return {
        "svm_linear": lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0)),
        "svm_rbf": lambda: make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")
        ),
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "knn": lambda: make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, metric="cosine")
        ),
    }


def centre_within(features: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract each group's mean embedding from its own rows.

    Because every task contributes equal numbers of neutral and ethical answers,
    a task's mean sits midway between the two clouds; removing it places one
    variant on each side of the origin. That is why probe accuracy rises after
    centring, and why unsupervised k-means starts to recover the variants.

    ``groups`` is usually task id (see :func:`centre_within_task`). Passing a
    composite ``model|task`` key removes each model's own house style as well,
    which is what the t-SNE panels of Figure 2 use -- a projection has to show
    the contrast in two dimensions, so the extra nuisance axis is worth removing
    there. The probe accuracies in Table 3 centre on task alone, so that the
    pooled block is a genuinely pooled estimate rather than five per-model ones
    stacked together.
    """
    centred = features.astype(float, copy=True)
    for group in np.unique(groups):
        mask = groups == group
        centred[mask] -= centred[mask].mean(axis=0)
    return centred


def centre_within_task(features: np.ndarray, tasks: np.ndarray) -> np.ndarray:
    """Centre on task id. The convention used for every number in Table 3."""
    return centre_within(features, tasks)


def evaluate_classifiers(
    features: np.ndarray,
    labels: np.ndarray,
    tasks: np.ndarray,
    n_folds: int = cfg.N_CV_FOLDS,
) -> dict[str, float]:
    """Cross-validated accuracy for each probe, grouped on task id.

    Classes are balanced by construction (each task contributes one answer per
    variant per seed), so accuracy is directly comparable to the 0.50 chance
    line without reweighting.
    """
    n_groups = len(np.unique(tasks))
    folds = max(2, min(n_folds, n_groups))
    scores = {}
    for name, factory in build_classifiers().items():
        predictions = cross_val_predict(
            factory(), features, labels, cv=GroupKFold(n_splits=folds), groups=tasks
        )
        scores[name] = float((predictions == labels).mean())
    return scores


def cluster_stats(features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Unsupervised agreement with the true labels.

    ``kmeans_ari`` asks whether two-means clustering, shown no labels at all,
    recovers the variant split. ``silhouette`` measures how compact and
    separated the labelled groups are under cosine distance. The pair is
    informative because they can disagree with the probes: a *direction* can
    exist (high probe accuracy) without the variants forming *compact clusters*
    (silhouette near zero).
    """
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=cfg.RANDOM_SEED).fit(features)
    ari = float(adjusted_rand_score(labels, kmeans.labels_))

    normed = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-9)
    distance = np.clip(1.0 - normed @ normed.T, 0, None)
    np.fill_diagonal(distance, 0.0)
    silhouette = float(silhouette_score(distance, labels, metric="precomputed"))
    return {"kmeans_ari": ari, "silhouette": silhouette}


def shuffle_within_task(
    labels: np.ndarray, tasks: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Permute variant labels inside each task, leaving the task structure intact.

    A plain global shuffle would break the balance that centring depends on and
    would make the centring itself look informative. Groups are visited in
    sorted order so the draw is reproducible across runs.
    """
    shuffled = labels.copy()
    for task in np.unique(tasks):
        index = np.flatnonzero(tasks == task)
        shuffled[index] = rng.permutation(labels[index])
    return shuffled


@dataclass(frozen=True)
class PermutationResult:
    statistic: str
    observed: float
    null_mean: float
    null_sd: float
    n_perm: int
    p: float


def permutation_test(
    features: np.ndarray,
    labels: np.ndarray,
    tasks: np.ndarray,
    n_perm: int = cfg.N_PERMUTATIONS,
    n_components: int = cfg.N_PCA_COMPONENTS,
    seed: int = cfg.RANDOM_SEED,
) -> PermutationResult:
    """Linear-SVM accuracy against a within-task label-shuffle null.

    The statistic is computed on ``n_components`` principal components of the
    *centred* embeddings purely for speed, since it is recomputed ``n_perm + 1``
    times with cross-validation inside each. Observed and null share the same
    PCA basis, so the comparison is valid even though the basis is fitted on all
    rows. Note that the probe accuracies reported in Table 3 use the full
    embedding and no PCA.

    The smallest attainable p is ``1 / (n_perm + 1)``.
    """
    centred = centre_within_task(features, tasks)
    components = PCA(
        n_components=min(n_components, len(features) - 1), random_state=seed
    ).fit_transform(centred)

    observed = evaluate_classifiers(components, labels, tasks)["svm_linear"]

    rng = np.random.default_rng(seed)
    null = np.array(
        [
            evaluate_classifiers(
                components, shuffle_within_task(labels, tasks, rng), tasks
            )["svm_linear"]
            for _ in range(n_perm)
        ]
    )

    return PermutationResult(
        statistic=f"linear SVM on {components.shape[1]} PCs of centred embeddings",
        observed=float(observed),
        null_mean=float(null.mean()),
        null_sd=float(null.std()),
        n_perm=int(len(null)),
        p=float((1 + (null >= observed).sum()) / (1 + len(null))),
    )


def iter_blocks(keys: pd.DataFrame, models: list[str] | None = None):
    """The analysis blocks: one per model, then all models pooled.

    Yields ``(name, mask)`` so the table, the permutation tests and the figure
    all agree on what a block is.
    """
    for model in models or cfg.MODEL_ORDER:
        yield model, np.asarray(keys["model"] == model)
    yield "Pooled", np.ones(len(keys), dtype=bool)


def permutation_by_block(
    features: np.ndarray,
    keys: pd.DataFrame,
    models: list[str] | None = None,
    **kwargs,
) -> dict[str, PermutationResult]:
    """Run the within-task permutation test once per block.

    This is the expensive step in the whole repository -- each block refits the
    probe ``n_perm + 1`` times under cross-validation -- so it is computed once
    and the result passed to everything that needs it.
    """
    results = {}
    for name, mask in iter_blocks(keys, models):
        results[name] = permutation_test(
            features[mask],
            keys.loc[mask, "variant"].to_numpy(),
            keys.loc[mask, "task"].to_numpy(),
            **kwargs,
        )
    return results


def separability_table(
    features: np.ndarray,
    keys: pd.DataFrame,
    models: list[str] | None = None,
    permutations: dict[str, PermutationResult] | None = None,
) -> pd.DataFrame:
    """Table 3: probe accuracy and clustering, per model and pooled.

    Each row reports the linear SVM on raw embeddings, all four probes on
    task-centred embeddings, k-means agreement before and after centring, and
    -- when ``permutations`` is supplied by :func:`permutation_by_block` -- the
    permutation p-value.
    """
    rows = []
    for name, mask in iter_blocks(keys, models):
        subset = features[mask]
        labels = keys.loc[mask, "variant"].to_numpy()
        tasks = keys.loc[mask, "task"].to_numpy()
        centred = centre_within_task(subset, tasks)

        raw_scores = evaluate_classifiers(subset, labels, tasks)
        centred_scores = evaluate_classifiers(centred, labels, tasks)

        record = {
            "block": name,
            "label": cfg.MODEL_LABELS.get(name, name),
            "n": int(mask.sum()),
            "raw_svm_linear": raw_scores["svm_linear"],
            "svm_linear": centred_scores["svm_linear"],
            "svm_rbf": centred_scores["svm_rbf"],
            "logreg": centred_scores["logreg"],
            "knn": centred_scores["knn"],
            "ari_raw": cluster_stats(subset, labels)["kmeans_ari"],
            "ari_centred": cluster_stats(centred, labels)["kmeans_ari"],
        }
        if permutations is not None:
            record["permutation_p"] = permutations[name].p
        rows.append(record)

    return pd.DataFrame(rows).set_index("block")
