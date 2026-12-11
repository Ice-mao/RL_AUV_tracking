"""Markdown table of the stress suite (sim_eval/run_stress.sh): one row per scenario, one column per policy tag,
"zone / collisions / lost" per hour with the change of the failures (collisions + lost) against the tag's nominal run.

    python sim_eval/stress_table.py [$UTD_DATA_ROOT/seval/stress] [tag ...]
"""

from __future__ import annotations

import glob
import json
import os
import sys

from utracker import paths
from utracker.stress import SCENARIOS, SUITE

d = sys.argv[1] if len(sys.argv) > 1 else paths.data("seval", "stress")
res = {}
for f in glob.glob(os.path.join(d, "*__*.json")):
    tag, scen = os.path.basename(f)[:-5].split("__", 1)
    res.setdefault(tag, {})[scen] = json.load(open(f))["mean_over_kinds"]
tags = sys.argv[2:] or sorted(res)
rows = ["nominal"] + [s for s in SUITE if any(s in res.get(t, {}) for t in tags)]


def cell(m, nom):
    fail = m["collisions_per_h"] + m["lost_per_h"]
    s = f"{m['in_zone']:.3f} / {m['collisions_per_h']:.1f} / {m['lost_per_h']:.1f}"
    if nom is not None:
        f0 = nom["collisions_per_h"] + nom["lost_per_h"]
        s += f" ({fail / max(f0, 1e-6):.1f}x)"
    return s


print("| scenario | what changes | " + " | ".join(tags) + " |")
print("|---|---|" + "---|" * len(tags))
for s in rows:
    what = "training distribution, L4" if s == "nominal" else SCENARIOS[s][2]
    cells = []
    for t in tags:
        m = res.get(t, {}).get(s)
        nom = None if s == "nominal" else res.get(t, {}).get("nominal")
        cells.append(cell(m, nom) if m else "")
    print(f"| {s} | {what} | " + " | ".join(cells) + " |")
print("\ncells: in-zone fraction / collisions per h / lost per h (failures relative to the policy's nominal run)")
