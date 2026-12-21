#!/usr/bin/env python3
"""Paper figure fig:scaling: mean and std of delta-m against the number of tasks."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "primary" / "phase2_data_final.csv"
OUT = ROOT / "paper_inputs" / "figs" / "scaling"
TASKS = [2, 4, 5, 8, 10, 20, 50]
METHODS = {"equal": "Equal", "uncertainty": "Uncertainty", "gradnorm": "GradNorm",
           "mgda": "MGDA-UB", "pcgrad": "PCGrad", "random": "Random",
           "tpe": "TPE", "simplexswarm": "SimplexSwarm"}

values = defaultdict(list)
with open(DATA, newline="") as handle:
    for row in csv.DictReader(handle):
        values[row["method"], row["benchmark"]].append(float(row["delta_m"]))

plt.figure(figsize=(9, 5.2))
for i, ((key, label), marker) in enumerate(zip(METHODS.items(), "os^vXDP*")):
    groups = [values[key, f"synth{k}"] for k in TASKS]
    assert all(len(g) == 30 for g in groups), f"{key}: expected 30 seeds per benchmark"
    plt.errorbar([x + (i - 3.5) * 0.07 for x in range(len(TASKS))],
                 [mean(g) for g in groups], yerr=[stdev(g) for g in groups],
                 label=label, marker=marker, capsize=2, elinewidth=0.8,
                 linewidth=2.4 if key == "simplexswarm" else 1.2)
plt.xticks(range(len(TASKS)), TASKS)
plt.xlabel("Number of tasks K")
plt.ylabel("Δm (%)")
plt.grid(alpha=0.3)
plt.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.14))
plt.tight_layout()
for suffix in (".pdf", ".svg"):
    plt.savefig(OUT.with_suffix(suffix))
print("wrote", OUT.with_suffix(".pdf"))
