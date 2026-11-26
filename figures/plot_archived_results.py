"""Draw the manuscript's unequal-budget, service-event and replay figures.

Run with Python 3, NumPy and Matplotlib. Inputs are the archived observations
under ../artifact/revision. No training, simulation or sampling is performed.
"""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "artifact" / "revision"
BLUE = "#245B82"
ORANGE = "#AA4D19"
GRAY = "#515961"
GRID = "#DEE3E7"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", facecolor="white")
    fig.savefig(OUT / f"{name}.png", facecolor="white", dpi=360)
    plt.close(fig)


def memory():
    """Show all five paired draws and their median within each of 12 cells."""
    with (DATA / "reuse" / "paired.csv").open(newline="") as stream:
        cells = defaultdict(list)
        for row in csv.DictReader(stream):
            key = row["dataset"], row["batch_kind"], int(row["k0"]), int(row["k1"])
            cells[key].append(row)

    dataset_names = {"cora": "Cora", "citeseer": "CiteSeer", "enron": "Enron"}
    strata = [(dataset, kind) for dataset in dataset_names for kind in ("random", "local")]
    schedules = [((8, 2), BLUE, "o", 0.16), ((2, 8), ORANGE, "^", -0.16)]
    fig, axes = plt.subplots(1, 2, figsize=(6.32, 2.95), sharey=True)
    fig.subplots_adjust(left=0.194, right=0.987, bottom=0.16, top=0.79, wspace=0.18)
    metrics = [
        ("forward_tensor_reduction", "(a)  Incremental forward tensor peak", (-2, 60), [0, 15, 30, 45, 60]),
        ("pipeline_rss_reduction", "(b)  Pipeline peak RSS", (-0.55, 1.65), [-0.5, 0, 0.5, 1, 1.5]),
    ]
    assert len(cells) == 12
    for ax, (metric, title, limits, ticks) in zip(axes, metrics):
        ax.axvline(0, color=GRAY, linewidth=0.8)
        ax.grid(axis="x", color=GRID)
        for i, (dataset, kind) in enumerate(strata):
            for schedule, color, marker, offset in schedules:
                rows = sorted(cells[dataset, kind, *schedule], key=lambda row: int(row["replicate"]))
                assert [int(row["replicate"]) for row in rows] == list(range(5))
                values = np.array([100 * float(row[metric]) for row in rows])
                center = len(strata) - 1 - i + offset
                ax.scatter(values, center + np.linspace(-0.065, 0.065, len(rows)),
                           s=11, marker=marker, facecolors="none", edgecolors=color,
                           linewidths=0.55, alpha=0.65, zorder=2)
                ax.scatter(np.median(values), center, s=27, marker=marker, color=color, zorder=3)
        ax.set(title=title, xlim=limits, xticks=ticks, xlabel="Paired reduction (%)", ylim=(-0.45, 5.45))
        for y in (1.5, 3.5):
            ax.axhline(y, color=GRID, linewidth=0.65)
    axes[0].set_yticks(range(5, -1, -1), [f"{dataset_names[g]}  {kind}" for g, kind in strata])
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", markersize=5,
                      label=f"Fanout [{s[0]}, {s[1]}]") for s, color, marker, _ in schedules]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, handletextpad=0.1)
    save(fig, "unequal_budget_memory")


def service():
    """Compare finite-panel estimates under both recorded interval procedures."""
    report = read_json(DATA / "sampling_audit" / "service_summary.json")
    rows = report["panels"]
    assert len(rows) == 4 and all(len(row["roots"]) == 12 for row in rows)
    fig, ax = plt.subplots(figsize=(6.32, 2.66))
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.21, top=0.84)
    margin = 100 * report["practical_scale"]
    ax.axvspan(-margin, margin, color="#F0F3F5", zorder=0)
    for x in (-margin, margin):
        ax.axvline(x, color=GRAY, linestyle=(0, (3, 3)), linewidth=0.75)
    ax.axvline(0, color=GRAY, linewidth=0.85)
    labels = []
    for i, row in enumerate(rows):
        primary = row["metrics"]["probability_fidelity_failure"]
        fan = ", ".join(map(str, row["fanout"]))
        law = {"uniform": "Uniform", "neighbor_enriched": "Enriched"}[row["law"]]
        labels.append(f"[{fan}]   {law}")
        intervals = [
            (primary["conditional_shift"]["mean"], row["primary_hoeffding_bonferroni_ci"],
             0.13, BLUE, "o", "Conditional, simultaneous bound"),
            (primary["native_shift"]["mean"], primary["native_shift"]["ci"],
             -0.13, ORANGE, "s", "Native, pointwise interval"),
        ]
        for estimate, (lo, hi), offset, color, marker, label in intervals:
            assert lo <= estimate <= hi
            errors = 100 * np.array([[estimate - lo], [hi - estimate]])
            ax.errorbar(100 * estimate, len(rows) - 1 - i + offset, xerr=errors,
                        fmt=marker, color=color, capsize=2.3, elinewidth=1.2,
                        markersize=4.0, label=label if i == 0 else None)
    ax.set(xlim=(-1.51, 1.51), ylim=(-0.45, 3.45), xticks=np.arange(-1.5, 1.51, 0.5),
           xlabel="Change in failure probability, merged minus singleton (percentage points)")
    ax.set_yticks(range(3, -1, -1), labels)
    ax.axhline(1.5, color=GRID, linewidth=0.65)
    fig.legend(loc="upper center", ncol=2, frameon=False)
    save(fig, "service_event_intervals")


def replay():
    """Show day-level contrasts and event-weighted trace totals without pooling days."""
    path = DATA / "traffic_bound"
    report = read_json(path / "summary.json")
    days = defaultdict(dict)
    with gzip.open(path / "daily.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["day"]), row["order"]
            days[key][int(row["first_fanout"])] = int(row["events"]), int(row["one_pp_certified"])
    by_day = defaultdict(dict)
    for (day, order), counts in days.items():
        assert counts[2] == counts[8]
        total, certified = counts[8]
        by_day[day][order] = 100 * certified / total
    original, shuffled = [], []
    for contrasts in by_day.values():
        original.append(contrasts["timestamp"])
        controls = [value for name, value in contrasts.items() if name != "timestamp"]
        assert len(controls) == 20
        shuffled.append(median(controls))
    assert len(original) == report["days"] == 129

    def coverage(schedules):
        values = [100 * row["one_pp_certified"] / row["events"] for row in schedules]
        assert values[0] == values[1]
        return values[0]

    trace = coverage(report["original"])
    permuted = np.array([coverage(rows) for rows in report["permutations"].values()])
    fig, (daily, pooled) = plt.subplots(1, 2, figsize=(6.32, 2.95),
                                       gridspec_kw={"width_ratios": [1, 1.06]})
    fig.subplots_adjust(left=0.10, right=0.987, bottom=0.19, top=0.87, wspace=0.48)
    daily.plot([0, 80], [0, 80], color=GRAY, linestyle=(0, (3, 3)), linewidth=0.85)
    daily.scatter(shuffled, original, s=15, color=BLUE, alpha=0.66, edgecolors="none")
    daily.set(xlim=(0, 80), ylim=(0, 80), xticks=[0, 20, 40, 60, 80], yticks=[0, 20, 40, 60, 80],
              xlabel="Shuffled order, median (%)", ylabel="Timestamp order (%)",
              aspect="equal", title="(a)  Daily coverage")
    daily.text(0.03, 0.97, "129 active days", transform=daily.transAxes, va="top", color=GRAY)
    pooled.bar([0, 1], [trace, median(permuted)], color=[BLUE, ORANGE], width=0.50, zorder=2)
    pooled.plot(np.linspace(0.81, 1.19, len(permuted)), permuted, "o", markeredgecolor="white",
                markeredgewidth=0.25, color="#403B39", markersize=2.6)
    for x, value in enumerate([trace, median(permuted)]):
        pooled.text(x, value + 1.0, f"{value:.2f}%", ha="center", weight="bold")
    pooled.set(ylim=(0, 30), yticks=[0, 10, 20, 30], ylabel="Certified requests (%)",
               title="(b)  Trace-wide coverage")
    pooled.set_xticks([0, 1], ["Timestamp\norder", "Shuffled\norder"])
    pooled.grid(axis="y", color=GRID)
    save(fig, "replay_certificates")


if __name__ == "__main__":
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.4,
                         "axes.titleweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#939DA4",
                         "axes.linewidth": 0.6, "axes.axisbelow": True, "grid.linewidth": 0.55,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "legend.fontsize": 7.7, "pdf.fonttype": 42}):
        memory()
        service()
        replay()
