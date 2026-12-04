"""Reproduce the README analysis from the two public development runs."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "outputs"
SILENT = {"switch_box", "switch_estimate", "drift"}


def main():
    rows = []
    for run in ("config3_fdev", "config3_fdevx"):
        data = json.loads((OUT / "failure_labels" / f"{run}.json").read_text(encoding="utf-8"))
        rows.extend(data["flights"])
    groups = defaultdict(list)
    for row in rows:
        condition = row["conditions"]["condition"]
        groups[condition].append(row)
    for condition, flights in sorted(groups.items()):
        print(condition, len(flights), Counter(f["failure"] for f in flights))

    queue = groups["A2"]
    silent = [f for f in queue if f["failure"] in SILENT]
    print("Silent cases:", len({f["trial"] for f in silent}), "scenes;", Counter(f["failure"] for f in silent))
    print("Median onset (s):", median(f["t_fail_s"] for f in silent))
    for level in ("other", "near_twin", "twin"):
        subset = [f for f in queue if f["conditions"]["distractor"] == level]
        print(level, len(subset), Counter(f["failure"] for f in subset))

    repeats = json.loads((OUT / "failure_map/repeat_rates.json").read_text(encoding="utf-8"))
    histogram = Counter()
    for flights in repeats["trials"].values():
        followup = [f for f in flights if f["round"] > 0]
        assert len(followup) == 4
        histogram[sum(f["group"] == "silent" for f in followup)] += 1
    print("Repeat histogram:", sorted(histogram.items()))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
    kinds = ["switch_estimate", "switch_box", "drift"]
    counts = Counter(f["failure"] for f in silent)
    left, right = axes
    bars = left.barh(["Estimate switch", "Box switch", "Drift"], [counts[k] for k in kinds], color="#2a78d6")
    left.invert_yaxis()
    left.bar_label(bars, padding=3)
    left.set(xlim=(0, max(counts.values()) + 2), xlabel="Flights", title="First silent failure in a queue")
    bars = right.bar(range(5), [histogram[k] for k in range(5)], color="#eb6834")
    right.bar_label(bars, padding=2)
    right.set(xticks=range(5), ylim=(0, max(histogram.values()) + 1.5), ylabel="Scenes",
              xlabel="Silent failures in four repeat flights", title="Recurrence in 14 selected scenes")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(OUT / "examples/queue_failure_analysis.png", dpi=300)


if __name__ == "__main__":
    main()
