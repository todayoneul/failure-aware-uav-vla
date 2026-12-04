"""Result figures for the READMEs, from finished evaluation summaries only (no sealed list or per-flight row is read):

    readme_monitor_results.png   (a) the sealed main evaluation, 170 flights run once (README 4.5, tables 6b-6c):
                                 self-confidence only vs monitor v2; (b) the new open check after it, 112 flights
                                 (README 4.6, table 6d; outputs/failure_map/monitor_rule_v3.json): v2 vs v3
    readme_redesignate.png       the 20 wrong first picks of the re-designation check, 80 open flights (README 4.7,
                                 outputs/failure_map/redesignate_rule.json): what each response leaves them doing

Style of the phase2-analysis skill (dataviz reference palette, first three slots; English in figures; the values are
in the README tables next to the figures). Run from the car_follow folder:
    uv run python scripts/make_readme_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import beta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "examples"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"

GROUPS = ["Silent switch\nor drift", "Occlusion\nloss", "Wrong\nfirst pick", "False alarm\n(lower is better)"]
# (k, n) per group, from README table 6b/6c (sealed main, finished summary) and table 6d (open check)
MAIN = {"Self-confidence only": [(10, 29), (4, 4), (0, 6), (19, 170)],
        "Monitor v2": [(7, 29), (4, 4), (4, 6), (4, 170)]}
COLOUR = {"Self-confidence only": BLUE, "Monitor v2": ORANGE, "Monitor v3": AQUA}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Malgun Gothic", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
        "legend.frameon": False, "axes.unicode_minus": False,
    })


def ci(k, n):
    """Clopper-Pearson 95% interval, as in the README tables."""
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def open_check():
    log = json.loads((ROOT / "outputs/failure_map/monitor_rule_v3.json").read_text(encoding="utf-8"))
    run = log["check_runs_log"][0]
    out = {}
    for name, key in (("Monitor v2", "v2"), ("Monitor v3", "v3")):
        g = run[key]["groups"]
        fa = run[key]["false_alarm"]
        out[name] = [(g[x]["rate"]["k"], g[x]["rate"]["n"]) for x in ("silent", "loss", "first_pick")] \
            + [(fa["k"], fa["n"])]
    return out


def bars(ax, data, title):
    names = list(data)
    width = 0.36
    for i, name in enumerate(names):
        for j, (k, n) in enumerate(data[name]):
            x = j + (i - (len(names) - 1) / 2) * (width + 0.03)
            r = k / n
            lo, hi = ci(k, n)
            ax.bar(x, 100 * r, width, color=COLOUR[name], label=name if j == 0 else None, zorder=2)
            ax.plot([x, x], [100 * lo, 100 * hi], color=INK2, lw=0.8, zorder=3)
            if k == 0:
                ax.plot([x - width / 2, x + width / 2], [0.6, 0.6], color=COLOUR[name], lw=1.5, zorder=3)
    ax.axvline(2.5, color=AXIS, lw=0.6)
    ax.set_xticks(range(len(GROUPS)), GROUPS)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Flights (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, handlelength=1.0)


def monitor_figure():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    bars(axes[0], MAIN, "a  Sealed main evaluation, run once (170 flights)")
    bars(axes[1], open_check(), "b  New open check after it (112 flights)")
    axes[1].set_ylabel("")
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handlelength=1.0)
    fig.text(0.01, -0.02, "Detected failures per group; whiskers: 95% interval. Values in the README tables.",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "readme_monitor_results.png")
    plt.close(fig)


def redesignate_figure():
    rule = json.loads((ROOT / "outputs/failure_map/redesignate_rule.json").read_text(encoding="utf-8"))
    s = rule["check_runs_log"][0]["summary"]
    wrong, alarmed = s["wrong_picks"], s["wrong_picks_alarmed"]
    w = s["wrong_pick_outcomes"]
    target, held, other = w.get("target", 0), w.get("failed", 0), w.get("other_car", 0)
    unalarmed = wrong - alarmed
    rows = [("No monitor", 0, 0, wrong),
            ("Stop on alarm", 0, alarmed, unalarmed),
            ("Stop, then re-designate", target, held, unalarmed + other)]
    segs = [("Back on the named car", AQUA), ("Held in place", BLUE), ("Follows another car", ORANGE)]
    fig, ax = plt.subplots(figsize=(7.2, 1.7))
    for i, (name, *vals) in enumerate(rows):
        left = 0
        for (label, colour), v in zip(segs, vals):
            if v:
                ax.barh(i, v, left=left, color=colour, height=0.55, zorder=2, edgecolor=SURFACE, linewidth=1.5)
            left += v
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, wrong)
    ax.set_xticks(range(0, wrong + 1, 4))
    ax.set_xlabel(f"Wrong first picks ({wrong} of {s['flights']} open check flights)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Response to a wrong first pick (monitor v3 in flight)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in segs]
    ax.legend(handles, [label for label, _ in segs], loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3,
              handlelength=1.0)
    fig.savefig(OUT / "readme_redesignate.png")
    plt.close(fig)


def main():
    style()
    monitor_figure()
    redesignate_figure()
    for f in ("readme_monitor_results.png", "readme_redesignate.png"):
        print(f"outputs/examples/{f}  {(OUT / f).stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
