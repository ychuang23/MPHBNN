"""Render the benchmark figures from evaluated cases without a display server."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from .intervals import NOMINAL_LEVEL


_INK = "#173344"
_MUTED = "#476474"
_MODELS = ("MPHBNN", "MFNN", "DNN", "Poly", "JC", "JC-W", "JC-ZA")


def _comparison(cases):
    """Color the individual MAEs and average each model over conditions."""
    mae = np.array([
        [np.mean(np.abs(case["predictions"][model] - case["y"])) for model in _MODELS]
        for case in cases
    ])
    # log1p preserves distinctions between small errors and permits zero MAE.
    scale = mpl.colors.Normalize()(np.log1p(mae))
    palette = mpl.colors.LinearSegmentedColormap.from_list(
        "errors", ["#eef7f7", "#9ddad5", "#38949b", "#195c77", "#132b46"]
    )
    n = len(cases)
    height = 2.25 + 0.52 * n
    fig = Figure(figsize=(11.6, height))
    ax = fig.add_axes([0.035, 0.24 / height, 0.93, 1 - 1.28 / height])
    ax.set(xlim=(-1.38, len(_MODELS)), ylim=(n + 1.16, -0.96))
    ax.set_axis_off()
    fig.text(0.035, 1 - 0.49 / height, "Mean absolute error by test condition", size=19, weight="bold")
    fig.text(0.035, 1 - 0.84 / height, "Error in MPa. Darker cells indicate larger errors on a log scale.",
             size=11, color=_MUTED)

    ax.text(-1.36, -0.46, "Condition", va="center", weight="bold")
    for j, name in enumerate(_MODELS):
        ax.text(j + 0.5, -0.46, name, ha="center", va="center", weight="bold")
    for i, case in enumerate(cases):
        ax.text(-1.36, i + 0.5, case["id"], va="center")
        for j, value in enumerate(mae[i]):
            color = palette(scale[i, j])
            ax.add_patch(Rectangle((j, i), 1, 1, fc=color, ec="white", lw=2))
            ax.text(j + 0.5, i + 0.5, f"{value:,.2f}", va="center", ha="center",
                    color="#071b25" if scale[i, j] < 0.52 else "white")
    ax.axhline(n + 0.08, color=_INK, lw=1)
    ax.text(-1.36, n + 0.64, "Mean", va="center", weight="bold")
    for j, value in enumerate(mae.mean(axis=0)):
        ax.text(j + 0.5, n + 0.64, f"{value:,.2f}", ha="center", va="center", weight="bold")
    return fig


def _curves(cases):
    """Keep measured points in acquisition order and draw the band in strain order."""
    cols = min(4, len(cases) + 1)
    rows = len(cases) // cols + 1
    width = 3 * cols + 0.6
    height = 1.60 + 2.90 * rows
    fig = Figure(figsize=(width, height))
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    fig.subplots_adjust(left=0.94 / width, right=1 - 0.25 / width,
                        top=1 - 1.48 / height, bottom=0.78 / height,
                        hspace=0.60, wspace=0.37)
    fig.text(0.47 / width, 1 - 0.49 / height, "Stress–strain curves", size=19, weight="bold")
    fig.text(0.47 / width, 1 - 0.84 / height, "Axes are scaled separately for each test condition.",
             color=_MUTED, size=11)
    fig.supxlabel("Strain", y=0.15 / height, size=12)
    fig.supylabel("Stress (MPa)", x=0.15 / width, size=12)

    for case, ax in zip(cases, axes):
        order = np.argsort(case["x"], kind="stable")
        x = case["x"][order]
        mu = case["predictions"]["MPHBNN"][order]
        ax.fill_between(x, case["lower"][order], case["upper"][order], color="#c7e2c5",
                        label=f"{NOMINAL_LEVEL:.2%} nominal PI")
        if "epistemic_lower" in case:
            ax.fill_between(x, case["epistemic_lower"][order], case["epistemic_upper"][order],
                            color="#9de2ee", label="Epistemic band")
        ax.plot(case["x"], case["y"], color=_INK, lw=1.35, label="Reference stress")
        ax.plot(x, mu, color="#c34718", lw=1.7, label="MPHBNN mean")
        ax.set_title(case["id"], loc="left", weight="bold", size=12, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce6ea")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#8ba4af")
        ax.tick_params(labelsize=9.5, colors=_MUTED, length=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.margins(x=0.03, y=0.08)

    for unused in axes[len(cases):]:
        unused.set_axis_off()
    handles, labels = axes[0].get_legend_handles_labels()
    axes[len(cases)].legend(handles, labels, loc="center left", frameon=False, labelspacing=1.2)
    return fig


def _poc(coverage):
    """Display empirical POC in case order, using the same values as the CSV."""
    fig = Figure(figsize=(max(7.6, len(coverage) * 1.08), 4.6))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.27, top=0.80)
    ax = fig.subplots()
    fig.text(0.11, 0.91, "Prediction coverage by condition", size=16, weight="bold")
    fig.text(0.11, 0.85, f"MPHBNN   /   {NOMINAL_LEVEL:.2%} nominal pointwise interval",
             color=_MUTED, size=10)
    x = np.arange(len(coverage))
    poc = np.array([row[2] for row in coverage]) * 100
    ax.plot(x, poc, marker="o", linewidth=1.8, color="#167b79")
    for i, value in enumerate(poc):
        below = 0 < i < len(poc) - 1 and 12 < value < min(poc[i - 1], poc[i + 1])
        ax.annotate(f"{value:.2f}%", (i, value), xytext=(0, -8 if below else 8),
                    textcoords="offset points", va="top" if below else "bottom",
                    ha="center", color=_INK, size=9, bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_xticks(x, [row[0] for row in coverage], rotation=32, ha="right", fontsize=9)
    ax.set(xlim=(-0.48, len(x) - 0.52), ylim=(0, 112), ylabel="Empirical POC (%)")
    ax.set_yticks(np.arange(0, 101, 20))
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce6ea")
    return fig


def make_figures(cases, output_dir, coverage):
    """Write MAE and stress comparison plots in PNG and vector PDF formats.

    Each case supplies an id, strain x, stress y, one prediction per model,
    and both MPHBNN interval endpoints. All series are 1D NumPy arrays.
    """
    if not cases:
        raise ValueError("At least one evaluated case is required.")
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white", "text.usetex": False,
        "text.color": _INK, "axes.titlecolor": _INK, "axes.labelcolor": _INK,
    }):
        for stem, render, source in (("model_comparison", _comparison, cases),
                                     ("stress_curves", _curves, cases),
                                     ("poc_by_condition", _poc, coverage)):
            fig = render(source)
            fig.savefig(dest / f"{stem}.png", dpi=200)
            fig.savefig(dest / f"{stem}.pdf", metadata={"CreationDate": None})
