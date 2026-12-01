"""Slide figures and local-only photographic evidence sheets for the frozen Phase 5 study."""

from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from PIL import Image

from src.ablation_study import DOMAINS, KS, METHODS, NAMES

NAVY, TEAL, AMBER = "#223b56", "#007c72", "#ad5424"
GRID = "#dbe2e8"


def canvas(n, title, subtitle, *, height=6.1):
    fig, axes = plt.subplots(1, n, figsize=(13, height), squeeze=False)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.76, bottom=0.19, wspace=0.31)
    fig.text(0.055, 0.925, title, fontsize=24, fontweight="bold", color=NAVY)
    fig.text(0.056, 0.86, subtitle, fontsize=13, color="#415567")
    return fig, axes[0]


def precision_axis(ax, labels):
    ax.set_xlim(-0.025, 1.025)
    ax.set_xticks(np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=5)


def point(ax, y, metric, color):
    if metric["precision"] is not None:
        ax.scatter(metric["precision"], y, s=54, color=color, zorder=3)
    else:
        lo, hi = metric["lower_bound"], metric["upper_bound"]
        ax.hlines(y, lo, hi, color=color, lw=3, zorder=3)
        ax.vlines([lo, hi], y - 0.065, y + 0.065, color=color, lw=1.9, zorder=3)


def finish(fig, path, groups=()):
    if groups:
        markers = [Line2D([], [], linestyle="", marker="s", color=c, label=n) for n, c in groups]
        fig.legend(
            handles=markers,
            loc="lower left",
            bbox_to_anchor=(0.049, 0.071),
            ncol=len(groups),
            frameon=False,
            columnspacing=1.8,
            handlelength=1.0,
        )
    fig.text(
        0.055,
        0.039,
        "Dot = resolved precision     |—| = range permitted by Uncertain labels",
        fontsize=10,
        color="#516472",
    )
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def panel_series(path, title, subtitle, panels, labels, groups, metric_at):
    fig, axes = canvas(len(panels), title, subtitle)
    offsets = [0] if len(groups) == 1 else [-0.14, 0.14]
    for j, (ax, panel) in enumerate(zip(axes, panels)):
        ax.set_title(panel, loc="left", pad=10, fontweight="bold", fontsize=15, color=NAVY)
        precision_axis(ax, labels if j == 0 else [""] * len(labels))
        for i in range(len(labels)):
            for (name, color), offset in zip(groups, offsets):
                point(ax, i + offset, metric_at(j, i, name), color)
    finish(fig, path, groups if len(groups) > 1 else ())


def render_charts(directory, cells, negatives):
    directory.mkdir()
    cuts = [f"P@{k}" for k in KS]
    methods = [NAMES[m] for m in METHODS]
    panel_series(
        directory / "01_candidate_precision.png",
        "Precision across six locked methods",
        "Combined candidate ranking  ·  160 images  ·  all displayed Top-K decisions covered",
        cuts,
        methods,
        [("Candidate", TEAL)],
        lambda j, i, _: cells["candidate", "Combined", METHODS[i], KS[j]],
    )
    a = cells["candidate", "Combined", "v1", 20]
    b = cells["candidate", "Combined", "hybrid_1", 20]
    fig, axes = canvas(
        1,
        "Class baseline and Class + Spatial",
        "Combined candidate ranking  ·  confirmed positives among the first 5, 10 and 20 images",
    )
    ax = axes[0]
    xs = np.arange(3)
    w = 0.31
    for shift, method, color in ((-0.5, "v1", NAVY), (0.5, "hybrid_1", TEAL)):
        metric = [cells["candidate", "Combined", method, k] for k in KS]
        bars = ax.bar(
            xs + shift * w, [m["lower_bound"] for m in metric], w, color=color, label=NAMES[method], zorder=2
        )
        for bar, m in zip(bars, metric):
            x = bar.get_x() + w / 2
            if m["uncertain"]:
                ax.vlines(x, m["lower_bound"], m["upper_bound"], color=AMBER, lw=2)
            ax.text(
                x,
                m["upper_bound"] + 0.025,
                f"{m['positives']}/{m['k']}",
                ha="center",
                fontweight="bold",
                color=color,
            )
    ax.set_ylim(0, 1)
    ax.set_xticks(xs, cuts)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    fig.text(
        0.15,
        0.065,
        f"At K = 20, Hybrid 1 retrieves {b['positives'] - a['positives']} more confirmed positives.",
        color=NAVY,
        fontsize=14,
    )
    fig.savefig(directory / "02_class_and_spatial.png", dpi=200)
    plt.close(fig)

    fig, axes = canvas(
        3,
        "Candidate precision by image source",
        "Source-specific Top-K uses the original score order within each 80-image source.",
        height=6.4,
    )
    for j, (domain, ax) in enumerate(zip(DOMAINS, axes)):
        ax.set_title(domain, fontsize=15, fontweight="bold", loc="left", pad=10, color=NAVY)
        arr = np.array([[cells["candidate", domain, m, k]["lower_bound"] for k in KS] for m in METHODS])
        ax.imshow(arr, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(3), cuts)
        ax.set_yticks(range(len(methods)), methods if j == 0 else [""] * len(methods))
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        for i, m in enumerate(METHODS):
            for c, k in enumerate(KS):
                v = cells["candidate", domain, m, k]
                lab = (
                    f"{100 * v['lower_bound']:.0f}"
                    if v["precision"] is not None
                    else f"{100 * v['lower_bound']:.0f}–{100 * v['upper_bound']:.0f}"
                )
                ax.text(
                    c,
                    i,
                    lab,
                    ha="center",
                    va="center",
                    color="white" if arr[i, c] >= 0.6 else NAVY,
                    fontsize=12,
                )
    fig.text(
        0.055,
        0.065,
        "Values in %. Ranges span the lower and upper precision bounds. Shading encodes the lower bound.",
        fontsize=12,
    )
    fig.savefig(directory / "03_cross_domain.png", dpi=200)
    plt.close(fig)
    panel_series(
        directory / "04_development_candidate.png",
        "Development and candidate precision",
        "Combined rankings  ·  development n = 40  ·  candidate n = 160, with pooled judgments",
        cuts,
        methods,
        [("Development", NAVY), ("Candidate", TEAL)],
        lambda j, i, g: cells[g.lower(), "Combined", METHODS[i], KS[j]],
    )
    panel_series(
        directory / "05_prompt_engineering.png",
        "Changing the text prompt",
        "Candidate precision using the same GELU image features and checkpoint",
        DOMAINS,
        cuts,
        [("Original", NAVY), ("Prompt 4", TEAL)],
        lambda j, i, g: cells["candidate", DOMAINS[j], "v2" if g == "Original" else "prompt_4", KS[i]],
    )
    cm = ("v2", "prompt_4", "v4")
    panel_series(
        directory / "06_activation.png",
        "Changing the CLIP activation",
        "Paired development audit  ·  both towers re-encoded with the same checkpoint",
        [NAMES[m] for m in cm],
        cuts,
        [("GELU", NAVY), ("QuickGELU", AMBER)],
        lambda j, i, g: cells[
            "development", "Combined", cm[j] + ("_quickgelu" if g == "QuickGELU" else ""), KS[i]
        ],
    )

    fig, axes = canvas(
        1,
        "What appeared in negative Top-20 results",
        "Combined candidate rankings  ·  object presence recorded in the confirmed review",
    )
    ax = axes[0]
    left = np.zeros(len(METHODS))
    cats = ["Both visible", "Car only", "Person only", "Neither visible", "Unspecified"]
    for category, color in zip(cats, [NAVY, TEAL, AMBER, "#8493a3", "#c3cdd2"]):
        counts = np.array([negatives[m][category] for m in METHODS])
        if not counts.any():
            continue
        ax.barh(np.arange(len(METHODS)), counts, left=left, color=color, height=0.6, label=category)
        for i, n in enumerate(counts):
            if n:
                ax.text(
                    left[i] + n / 2, i, str(n), color="white", ha="center", va="center", fontweight="bold"
                )
        left += counts
    ax.set_yticks(range(len(methods)), methods)
    ax.invert_yaxis()
    ax.set_xlabel("Confirmed negative placements")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    ax.set_xlim(0, max(left) * 1.22)
    fig.text(
        0.055, 0.05, "An image can appear in multiple methods. Uncertain entries are excluded.", fontsize=12
    )
    fig.savefig(directory / "07_negative_composition.png", dpi=200)
    plt.close(fig)


def render_sheets(root, directory, errors):
    directory.mkdir()
    for start in range(0, len(errors), 4):
        fig = plt.figure(figsize=(13, 9), facecolor="white")
        grid = fig.add_gridspec(
            2, 2, left=0.045, right=0.965, bottom=0.04, top=0.91, hspace=0.12, wspace=0.08
        )
        fig.text(0.045, 0.952, "Reviewed retrieval examples", fontsize=22, fontweight="bold", color=NAVY)
        fig.text(0.965, 0.954, f"Local evidence sheet  {start // 4 + 1}", ha="right", fontsize=13, color=TEAL)
        for cell, r in zip(grid, errors[start : start + 4]):
            sub = cell.subgridspec(2, 1, height_ratios=(2.45, 1.55), hspace=0.05)
            image_ax = fig.add_subplot(sub[0])
            image_ax.axis("off")
            with Image.open(root / r["relative_path"]) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((1200, 650), Image.Resampling.LANCZOS)
                image_ax.imshow(rgb)
            ax = fig.add_subplot(sub[1])
            ax.axis("off")
            ax.text(
                0,
                1.0,
                r["image_id"] + "   ·   " + r["relevance"].title(),
                va="top",
                fontsize=13,
                fontweight="bold",
                color=NAVY,
            )
            ax.text(
                0,
                0.77,
                f"{r['split'].title()}  ·  {r['source']}  ·  {NAMES[r['method']]}  #{r['combined_rank']}",
                fontsize=10,
                color=TEAL,
                va="top",
            )
            ax.text(0, 0.56, fill(r["observed_evidence"], width=80), fontsize=10, va="top", linespacing=1.25)
            ax.text(
                0,
                0.21,
                fill("Interpretation: " + r["interpretation"], width=83),
                fontsize=9,
                va="top",
                color="#435466",
            )
        fig.savefig(directory / f"reviewed_cases_{start // 4 + 1}.png", dpi=175)
        plt.close(fig)
