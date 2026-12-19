"""Rebuild the report figures from archived pictures and replayed CSVs (Matplotlib)."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
BLUE, RED, INK, MUTED = "#006b68", "#ad4620", "#1c3038", "#829199"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.55,
    }
)


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#dfe4e5", lw=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=3)


def paintings(dest):
    items = sorted(
        (float(r["gap_C"]), r["id"])
        for r in rows("results/descriptions/paintings.csv")
        if r["split"] == "extension" and r["usable"] == "3"
    )
    assert len(items) == 13
    fig, ax = plt.subplots(figsize=(3.27, 2.95))
    fig.subplots_adjust(top=0.875, left=0.17, right=0.98, bottom=0.159)
    style(ax)
    vals = [v for v, _ in items]
    ax.axvline(0, lw=0.7, color=INK)
    ax.axvline(mean(vals), lw=0.9, ls="--", color=INK)
    for y, (v, name) in enumerate(items):
        col = BLUE if v >= 0 else RED
        ax.plot([0, v], [y, y], lw=1.5, color=col)
        ax.plot(v, y, marker="o" if v >= 0 else "s", ms=4, color=col)
    ax.set(
        yticks=range(len(items)),
        yticklabels=[k for _, k in items],
        xlim=(-0.93, 2.23),
        ylim=(-0.6, 12.6),
        xlabel="Additional contrast (nats per token)",
    )
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.tick_params(axis="x", labelsize=7.5)
    fig.text(
        0.02,
        0.94,
        f"Mean {mean(vals):+.3f} (dashed)     Median {median(vals):+.3f}",
        fontweight="bold",
    )
    save(fig, dest / "heterogeneity.pdf")


def margins(dest):
    data = rows("results/pairs/transfer.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.72, 2.47), sharey=True)
    fig.subplots_adjust(left=0.066, right=0.985, bottom=0.217, top=0.79, wspace=0.12)
    for ax, task, title in zip(axes, ("color", "detail"), ("Color", "Sharpness")):
        group = [r for r in data if r["task"] == task]
        assert len(group) == 8
        offset = float(group[0]["constant"])
        style(ax)
        ax.axvline(offset, color=INK, lw=1, ls="--")
        for y, r in enumerate(group):
            a, b, c = [
                float(r[key]) for key in ("original_left", "original_right", "local_offset")
            ]
            ax.plot([a, b], [y, y], color=MUTED, lw=1.25, zorder=2)
            ax.plot(a, y, "o", ms=5, color=BLUE, zorder=3)
            ax.plot(b, y, "s", ms=4.2, color=RED, zorder=3)
            ax.plot(c, y, "|", ms=9, mew=1.2, color="black", zorder=4)
        ax.set(
            yticks=range(8),
            yticklabels=[r["id"] for r in group],
            xlim=(0, 8.35),
            ylim=(7.55, -0.55),
            xticks=range(9),
        )
        ax.set_title(
            f"{title}     |     Global offset {offset:.3f}",
            fontsize=9.2,
            loc="left",
            fontweight="bold",
        )
    axes[1].tick_params(axis="y", labelleft=True)
    keys = [
        Line2D([], [], color=col, marker=mark, linestyle="None", ms=ms, label=label)
        for col, mark, ms, label in [
            (BLUE, "o", 5, "Original left"),
            (RED, "s", 4.5, "Original right"),
            (INK, "|", 9, "Local offset"),
        ]
    ]
    keys.append(Line2D([], [], color=INK, ls="--", lw=1, label="Global offset"))
    fig.legend(handles=keys, ncol=4, frameon=False, loc="upper center", columnspacing=1.4)
    fig.text(
        0.5, 0.025, "Log probability of left minus log probability of right (nats)", ha="center"
    )
    save(fig, dest / "validation.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    dest = parser.parse_args().output
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("original", "gray", "blur", "shuffle_17"):
        copyfile(
            ROOT / "experiments" / "images" / "1296" / (name + ".png"), dest / (name + ".png")
        )
    for name in ("1294_color", "1610_scene"):
        for i in [0, 1]:
            file = f"{name}_{i}.png"
            copyfile(ROOT / "experiments" / "counterfactual" / "stimuli" / file, dest / file)
    paintings(dest)
    margins(dest)


if __name__ == "__main__":
    main()
