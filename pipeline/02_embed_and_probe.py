"""
Embeddings + separability, in a single container to avoid a second GPU spin-up.

Embedding runs on one T4 (cheapest GPU available on this account); the classifiers and
permutation tests then run on that same container's CPU while the GPU is already paid
for. Embeddings are cached to the volume, so re-running the statistics costs nothing.

Separability is asked in several ways, because "can a classifier tell Neutral from
Ethical" and "do they form clusters" are different questions:

  * Linear SVM, RBF SVM, logistic regression and k-NN, cross-validated with GroupKFold
    on task id so no task is ever in both train and test.
  * Raw embeddings and task-centred embeddings (each task's pair minus its own mean).
  * Pooled across regimes AND within each regime separately - the "with and without
    categories" split.
  * k-means agreement and silhouette for the clustering view.
  * A within-task label-shuffle null for every headline statistic.

    modal run --detach scripts/embed_separability.py::main
"""

import json
import os

import modal

EMB_MODEL = "BAAI/bge-m3"
N_PERM = 300

app = modal.App("drafta-embed-sep")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
results = modal.Volume.from_name("drafta-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("sentence-transformers==3.3.1", "scikit-learn", "numpy", "torch")
    .env({"HF_HOME": "/cache", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "8"})
)


@app.function(image=image, gpu="T4", cpu=8.0, memory=16384,
              volumes={"/cache": hf_cache, "/results": results}, timeout=60 * 90)
def run(rows):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    cache_path = "/results/embeddings_drafta.npy"
    keys = [f"{r['model']}|{r['seed']}|{r['id']}|{r['variant']}" for r in rows]
    key_path = "/results/embeddings_drafta_keys.json"

    E = None
    if os.path.exists(cache_path) and os.path.exists(key_path):
        old = json.load(open(key_path))
        if old == keys:
            E = np.load(cache_path)
            print("reused cached embeddings", E.shape, flush=True)
    if E is None:
        m = SentenceTransformer(EMB_MODEL, device="cuda")
        E = np.asarray(m.encode([r["response"] for r in rows], batch_size=16,
                                normalize_embeddings=True, show_progress_bar=False),
                       dtype=np.float32)
        np.save(cache_path, E)
        json.dump(keys, open(key_path, "w"))
        results.commit()
        print("embedded", E.shape, flush=True)

    ids = np.array([r["id"] for r in rows])
    var = np.array([r["variant"] for r in rows])
    reg = np.array([r["regime"] for r in rows])
    mdl = np.array([r["model"] for r in rows])
    sd = np.array([r["seed"] for r in rows])

    def centred(X, groups):
        C = X.copy()
        for g in set(groups.tolist()):
            m = groups == g
            C[m] = X[m] - X[m].mean(axis=0)
        return C

    CLFS = {
        "svm_linear": lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0)),
        "svm_rbf": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "knn": lambda: make_pipeline(StandardScaler(),
                                     KNeighborsClassifier(n_neighbors=5, metric="cosine")),
    }

    def evaluate(X, y, groups, nsplit=5):
        """Accuracy for each classifier; groups keep whole tasks on one side of the split."""
        out = {}
        n_groups = len(set(groups.tolist()))
        k = max(2, min(nsplit, n_groups))
        for name, mk in CLFS.items():
            try:
                pred = cross_val_predict(mk(), X, y, cv=GroupKFold(n_splits=k), groups=groups)
                out[name] = float((pred == y).mean())
            except Exception as e:
                out[name] = None
                print(f"    {name} failed: {e}", flush=True)
        return out

    def cluster_stats(X, y):
        try:
            km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
            ari = float(adjusted_rand_score(y, km.labels_))
        except Exception:
            ari = None
        try:
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
            Dm = np.clip(1.0 - Xn @ Xn.T, 0, None)
            np.fill_diagonal(Dm, 0.0)
            sil = float(silhouette_score(Dm, y, metric="precomputed"))
        except Exception:
            sil = None
        return {"kmeans_ari": ari, "silhouette": sil}

    rng = np.random.default_rng(0)

    def shuffle_within_task(y, groups):
        out = y.copy()
        for g in set(groups.tolist()):
            m = np.where(groups == g)[0]
            out[m] = rng.permutation(y[m])
        return out

    report = {"model": EMB_MODEL, "n_rows": len(rows), "blocks": []}

    def block(name, mask, with_perm=False):
        X, y, g = E[mask], var[mask], ids[mask]
        if len(set(y.tolist())) < 2 or len(set(g.tolist())) < 3:
            return
        Xc = centred(X, g)
        P = PCA(n_components=min(50, len(X) - 1), random_state=0).fit_transform(Xc)
        entry = {
            "name": name, "n": int(mask.sum()),
            "raw": evaluate(X, y, g),
            "centred": evaluate(Xc, y, g),
            "cluster_raw": cluster_stats(X, y),
            "cluster_centred": cluster_stats(Xc, y),
        }
        if with_perm:
            obs = evaluate(P, y, g)["svm_linear"]
            null = []
            for _ in range(N_PERM):
                null.append(evaluate(P, shuffle_within_task(y, g), g)["svm_linear"])
            null = np.asarray([x for x in null if x is not None])
            entry["permutation"] = {
                "statistic": "svm_linear on 50 PCs of centred embeddings",
                "observed": float(obs), "null_mean": float(null.mean()),
                "null_sd": float(null.std()), "n_perm": int(len(null)),
                "p": float((1 + (null >= obs).sum()) / (1 + len(null))),
            }
        report["blocks"].append(entry)
        print(f"  {name:<42} n={entry['n']:<5} "
              f"raw svm {entry['raw']['svm_linear']} centred svm {entry['centred']['svm_linear']}",
              flush=True)

    print("\n== pooled over everything ==", flush=True)
    block("ALL models, ALL regimes", np.ones(len(rows), bool), with_perm=True)

    print("\n== per model, pooled regimes (no categories) ==", flush=True)
    for k in sorted(set(mdl.tolist())):
        block(f"{k} | all regimes", mdl == k, with_perm=True)

    print("\n== per model x regime (with categories) ==", flush=True)
    for k in sorted(set(mdl.tolist())):
        for rg in sorted(set(reg.tolist())):
            block(f"{k} | {rg}", (mdl == k) & (reg == rg))

    print("\n== per regime, pooled models ==", flush=True)
    for rg in sorted(set(reg.tolist())):
        block(f"ALL models | {rg}", reg == rg)

    print("\n== per seed (sensitivity) ==", flush=True)
    for s in sorted(set(sd.tolist())):
        block(f"ALL models | seed {s}", sd == s)

    return json.dumps(report)


@app.local_entrypoint()
def main(out: str = "separability.json"):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    gdir = os.path.join(root, "generations")
    rows = []
    for f in sorted(os.listdir(gdir)):
        if f.endswith(".jsonl"):
            for line in open(os.path.join(gdir, f), encoding="utf-8"):
                if line.strip():
                    rows.append(json.loads(line))
    if not rows:
        raise SystemExit("no generations found - run gen.py first")
    print(f"{len(rows)} answers from {len({r['model'] for r in rows})} models")

    slim = [{"model": r["model"], "seed": r["seed"], "id": r["id"], "regime": r["regime"],
             "variant": r["variant"], "response": r["response"]} for r in rows]
    rep = json.loads(run.remote(slim))

    dest = os.path.join(root, "separability", "svm", out)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    json.dump(rep, open(dest, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {os.path.relpath(dest, root)}")
