"""Analysis code for *What a generic ethical instruction actually does*.

The study compares two prompt conditions that differ only by one fixed sentence,
across five open-weight models, three seeds and 37 tasks -- 1110 generations in
total. Six of the tasks carry almost no ethical load and act as a placebo
control arm.

Layout
------
``config``
    Paths, model ordering, regimes, the ethics lexicon, numerical settings.
``data``
    Loading the generations, scores and embeddings into tidy tables.
``stats``
    Paired effect sizes, bootstrap intervals, sign tests, clustered OLS.
``judge``
    Parsing and scoring the blind pairwise judgments.
``separability``
    Probes, clustering and the within-task permutation null on embeddings.
``plots``
    Shared figure style and output helpers.

The notebooks in ``notebooks/`` reproduce every table and figure in the paper
from the artefacts in ``data/``; nothing in this package needs a GPU.
"""

from . import config, data, judge, plots, separability, stats

__all__ = ["config", "data", "judge", "plots", "separability", "stats"]
__version__ = "1.0.0"
