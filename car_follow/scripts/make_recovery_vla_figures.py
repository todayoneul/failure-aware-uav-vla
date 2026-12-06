"""Generate publication-style figures for Phase 2 Recovery and Backbone 2 End-to-End VLA.

Matches the palette and typography of scripts/make_readme_figures.py (300 dpi, clean axes).
Reads only finished evaluation summary JSONs (never sealed lists).

Run from car_follow/:
    uv run python scripts/make_recovery_vla_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import beta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "examples"
FMAP = ROOT / "outputs" / "failure_map"
VLA_OUT = ROOT / "outputs" / "vla_eval"

BLUE, ORANGE, AQUA, AMBER, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#e6a817", "#9a9992"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Malgun Gothic", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
        "legend.frameon": False, "axes.unicode_minus": False,
    })


def ci(k, n):
    if n == 0:
        return 0.0, 0.0
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def make_recovery_figure():
    rule = json.loads((FMAP / "recovery_rule.json").read_text(encoding="utf-8"))
    dev_ov = rule["dev_overpass_summary"]
    dev_sw = rule["dev_silent_summary"]
    chk_ov = next(x["summary"] for x in rule["check_runs_log"] if x["what"] == "check_overpass")
    chk_sw = next(x["summary"] for x in rule["check_runs_log"] if x["what"] == "check_silent")
    rd_rule = json.loads((FMAP / "redesignate_rule.json").read_text(encoding="utf-8"))
    rd_s = rd_rule["check_runs_log"][0]["summary"]
    old_s = json.loads((FMAP / "demo_search_check.json").read_text(encoding="utf-8"))["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.75))

    # Panel a: Overpass occlusion reacquisition (v1 vs ReacquireV2 dev vs unseen open5_a3)
    ax = axes[0]
    items = [
        ("v1 baseline\n(dev, n=28)", old_s["reacquired_target"], old_s["with_search"], GRAY),
        ("ReacquireV2\n(dev, n=32)", dev_ov["reacquired_target_flights"], dev_ov["with_search"], BLUE),
        ("ReacquireV2\n(unseen, n=20)", chk_ov["reacquired_target_flights"], chk_ov["with_search"], AQUA),
    ]
    for i, (lbl, k, n, col) in enumerate(items):
        r = 100.0 * k / n
        lo, hi = ci(k, n)
        ax.bar(i, r, 0.56, color=col, zorder=2)
        ax.plot([i, i], [100 * lo, 100 * hi], color=INK2, lw=0.9, zorder=3)
        ax.text(i, min(103, 100 * hi + 2.5), f"{k}/{n}\n({r:.0f}%)", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(items)), [x[0] for x in items])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Target reacquired (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("a  Overpass occlusion recovery")

    # Panel b: Silent ID switch recovery outcome breakdown (dev vs unseen open5_a2)
    ax = axes[1]
    sets = [
        ("Dev silent\n(n=14)", dev_sw),
        ("Unseen open5_a2\n(n=14)", chk_sw),
    ]
    cats = [
        ("Target recovered", AQUA),
        ("Safe hold (twin / stop)", BLUE),
        ("Wrong car relock", ORANGE),
    ]
    bottoms = np.zeros(len(sets))
    for ci_idx, (cname, col) in enumerate(cats):
        vals = []
        for _, s in sets:
            tot = max(1, s["with_switch_recovery"])
            ok = s["switch_relocked_target_flights"]
            bad = s["switch_relocked_other_events"]
            safe = max(0, tot - ok - bad)
            vals.append(100.0 * ([ok, safe, bad][ci_idx]) / tot)
        ax.bar(range(len(sets)), vals, 0.48, bottom=bottoms, color=col, label=cname, zorder=2)
        for j, v in enumerate(vals):
            if v >= 12:
                ax.text(j, bottoms[j] + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=6.8, color="white",
                        fontweight="bold")
        bottoms += np.array(vals)
    ax.set_xticks(range(len(sets)), [x[0] for x in sets])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Alarmed flights (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("b  Silent ID switch recovery")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, handlelength=1.0)

    # Panel c: All 3 failure types unified (unseen prospective open checks)
    ax = axes[2]
    all3 = [
        ("Wrong first pick\n(open4_a2, 8/12)", rd_s["wrong_pick_outcomes"]["target"], rd_s["wrong_picks_alarmed"], BLUE),
        ("Overpass loss\n(open5_a3, 16/20)", chk_ov["reacquired_target_flights"], chk_ov["with_search"], AQUA),
        ("Silent switch\n(open5_a2, 10/14)", chk_sw["switch_relocked_target_flights"], chk_sw["with_switch_recovery"], ORANGE),
    ]
    for i, (lbl, k, n, col) in enumerate(all3):
        r = 100.0 * k / n
        lo, hi = ci(k, n)
        ax.bar(i, r, 0.56, color=col, zorder=2)
        ax.plot([i, i], [100 * lo, 100 * hi], color=INK2, lw=0.9, zorder=3)
        ax.text(i, min(103, 100 * hi + 2.5), f"{r:.0f}%", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.set_xticks(range(len(all3)), [x[0] for x in all3])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Recovered onto target (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("c  All 3 failure types (unseen checks)")

    fig.tight_layout(w_pad=1.6)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "readme_recovery_results.png")
    print("Wrote", OUT / "readme_recovery_results.png")


def make_vla_figure():
    """Generate Backbone 2 (End-to-End VLA) H1 + comparison figure once evaluation JSONs exist."""
    sum_p = FMAP / "vla_eval_summary.json"
    rule_p = FMAP / "recovery_rule.json"
    if not (sum_p.exists() and rule_p.exists()):
        print("VLA eval JSONs not yet present; skipping readme_vla_results.png")
        return
    vs = json.loads(sum_p.read_text(encoding="utf-8"))
    rec_rule = json.loads(rule_p.read_text(encoding="utf-8"))
    chk_ov = next(x["summary"] for x in rec_rule["check_runs_log"] if x["what"] == "check_overpass")
    chk_sw = next(x["summary"] for x in rec_rule["check_runs_log"] if x["what"] == "check_silent")
    fail = vs["failure_combined"]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8))

    ax = axes[0]
    conds = ["Clean road\n(sealed 60 / dev 40)", "Overpass\n(open5_a3, 20)", "Tight queue\n(open5_a2, 40 / 24)"]
    mod_vals = [97.4, 100 * chk_ov["mean_target_hold"], 100 * chk_sw["mean_target_hold"]]
    vla_vals = [100 * vs["clean_demo1_dev"]["mean_target_hold"],
                100 * vs["failure_open5_a3"]["mean_target_hold"],
                100 * vs["failure_open5_a2"]["mean_target_hold"]]
    x = np.arange(len(conds))
    ax.bar(x - 0.18, mod_vals, 0.34, color=BLUE, label="Backbone 1: Modular + v3 + Recovery", zorder=2)
    ax.bar(x + 0.18, vla_vals, 0.34, color=AQUA, label="Backbone 2: End-to-End VLA (Qwen3-VL-2B)", zorder=2)
    for xi, (mv, vv) in enumerate(zip(mod_vals, vla_vals)):
        ax.text(xi - 0.18, mv + 2, f"{mv:.1f}%", ha="center", va="bottom", fontsize=6.3, color=INK)
        ax.text(xi + 0.18, vv + 2, f"{vv:.1f}%", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.set_xticks(x, conds)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Mean target hold (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("a  Closed-loop hold (separate metrics/splits)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, handlelength=1.0)

    ax = axes[1]
    states = ["Normal\n(n=44)", "Beh. switch\n(17/17 med < 0.05)", "Occ. loss\n(19/22 med >= 0.50)"]
    vis_low = [fail.get("vis_low_normal_mean") or 0,
               fail.get("vis_low_beh_switch_mean") or 0,
               fail.get("vis_low_occ_loss_mean") or 0]
    stac_v = [fail.get("stac_normal_mean") or 0,
              fail.get("stac_beh_switch_mean") or 0,
              fail.get("stac_occ_loss_mean") or 0]
    x = np.arange(len(states))
    ax.bar(x - 0.18, vis_low, 0.34, color=ORANGE, label="Visibility head (1 - p_vis)", zorder=2)
    ax.bar(x + 0.18, stac_v, 0.34, color=BLUE, label="Action inconsistency (STAC)", zorder=2)
    for xi, (vl, sv) in enumerate(zip(vis_low, stac_v)):
        ax.text(xi - 0.18, vl + 0.02, f"{vl:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.text(xi + 0.18, sv + 0.02, f"{sv:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, states)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(1.05, max(vis_low + stac_v) * 1.25))
    ax.set_ylabel("Signal value (higher = alarm)")
    ax.grid(axis="x", visible=False)
    ax.set_title("b  H1 blind spot in End-to-End VLA (44 failure flights)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, handlelength=1.0)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "readme_vla_results.png")
    print("Wrote", OUT / "readme_vla_results.png")


if __name__ == "__main__":
    style()
    make_recovery_figure()
    make_vla_figure()

