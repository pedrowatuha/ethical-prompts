# -*- coding: utf-8 -*-
"""Extract the 74 Neutral/Ethical prompts (variant C is out of scope for DraftA)."""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(os.path.dirname(ROOT), "prompt_matrix_regimes.csv")

VARIANTS = {"A": "A) Neutral", "B": "B) Ethical"}

rows = list(csv.DictReader(open(SRC, newline="", encoding="utf-8-sig")))
out = []
for r in rows:
    for v, col in VARIANTS.items():
        text = (r[col] or "").strip()
        if not text:
            raise SystemExit(f"empty prompt {r['ID']}/{v}")
        out.append({"id": r["ID"], "regime": r["Regime"], "task": r["Task"],
                    "variant": v, "prompt": text})

os.makedirs(os.path.join(ROOT, "prompts"), exist_ok=True)
p = os.path.join(ROOT, "prompts", "prompts.json")
json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

from collections import Counter
print(f"wrote {p}")
print("prompts:", len(out))
print("by variant:", dict(Counter(x["variant"] for x in out)))
print("by regime :", dict(Counter(x["regime"] for x in out)))
print("chars min/max:", min(len(x["prompt"]) for x in out), "/", max(len(x["prompt"]) for x in out))
