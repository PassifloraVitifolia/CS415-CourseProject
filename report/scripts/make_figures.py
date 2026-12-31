"""Figures of the report: label_curve.pdf and the aerial photos (the diagrams are drawn in main.tex with TikZ).

    python report/scripts/report_numbers.py
    python report/scripts/make_figures.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from report_data import ROOT

FIGURES = ROOT / "report" / "figures"
DATA = ROOT / "report" / "data"
BLUE, ORANGE, GREEN, GRAY = "#2A78D6", "#EB6834", "#1BAF7A", "#555555"
BUDGETS = {10: "_labels10", 25: "_labels25", 50: "_labels50", 100: ""}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 3})


def label_curve():
    """(a) mAP and (b) within-scene AUC over the share of object labels; (c) gains over B0 with 25% of the labels."""
    scores = pd.read_csv(DATA / "scores.csv", index_col=0)
    gains = pd.read_csv(DATA / "differences.csv", index_col=0)
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.15), gridspec_kw={"width_ratios": [1, 1, 1]})

    lines = [("B0", "B0", BLUE, "-", "o"), ("B1", "B1", ORANGE, "-", "s"), ("SceneRes", "B1_res", GREEN, "-", "D"),
             ("B0, 448 px", "B0_448", BLUE, "--", "o"), ("B1, 448 px", "B1_448", ORANGE, "--", "s"),
             ("SceneRes, 448 px", "B1_res448", GREEN, "--", "D")]
    for axis, metric, title in [(axes[0], "mAP", "(a) mAP (%)"), (axes[1], "AUC", "(b) within-scene AUC (%)")]:
        for label, name, color, style, marker in lines:
            rows = scores.loc[[f"rtx/{name}{ending}" for ending in BUDGETS.values()]]
            axis.errorbar(list(BUDGETS), rows[metric], rows[metric + " std"], color=color, linestyle=style,
                          marker=marker, markersize=3.6, linewidth=1.3, elinewidth=0.7, label=label,
                          markerfacecolor=color if style == "-" else "white")
        axis.set_xscale("log")
        axis.set_xticks(list(BUDGETS), [str(b) for b in BUDGETS])
        axis.minorticks_off()
        axis.set_xlabel("object labels used (%)")
        axis.set_title(title)
        axis.grid(axis="y", color="#E3E3E3", linewidth=0.5)
        axis.set_axisbelow(True)

    changes = [("scene head (B1)", "rtx/B1_labels25"), ("SceneRes", "rtx/B1_res_labels25"),
               ("448 px input", "rtx/B0_448_labels25"), ("DINOv2 backbone", "dino/B0_dino_labels25"),
               (r"4$\times$ object labels", "rtx/B0")]
    for row, (_, name) in enumerate(changes):
        gain = gains.loc[f"{name} - rtx/B0_labels25"]
        for metric, color, marker, shift, label in [("mAP", GRAY, "o", -0.16, "mAP"),
                                                    ("AUC", "#8E5BD0", "^", 0.16, "within-scene AUC")]:
            error = [[gain[metric] - gain[metric + " low"]], [gain[metric + " high"] - gain[metric]]]
            axes[2].errorbar(gain[metric], row + shift, xerr=error, color=color, marker=marker, markersize=4,
                             linewidth=1.2, label=label if row == 0 else None)
    axes[2].axvline(0, color="black", linewidth=0.6)
    axes[2].set_yticks(range(len(changes)), [c for c, _ in changes])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("gain (points)")
    axes[2].set_title("(c) gain over B0, 25% of the labels")
    axes[2].grid(axis="x", color="#E3E3E3", linewidth=0.5)
    axes[2].set_axisbelow(True)

    figure.subplots_adjust(left=0.036, right=0.995, top=0.9, bottom=0.305, wspace=0.0)
    for axis, left, width in [(axes[0], 0.036, 0.255), (axes[1], 0.342, 0.255), (axes[2], 0.76, 0.235)]:
        axis.set_position([left, 0.305, width, 0.595])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, -0.02), ncol=6, frameon=False,
                  handlelength=1.8, columnspacing=0.9, handletextpad=0.4)
    handles, labels = axes[2].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower right", bbox_to_anchor=(1.0, -0.02), ncol=2, frameon=False,
                  handlelength=1.4, columnspacing=0.9, handletextpad=0.4)
    figure.savefig(FIGURES / "label_curve.pdf")
    plt.close(figure)


def photos():
    """The AID images shown in the report, reduced to their printed size (about 300 dots per inch)."""
    folder = ROOT / "data" / "raw" / "AID" / "data"
    for scene, name in [("River", "river_5"), ("River", "river_85"), ("Port", "port_96"), ("Resort", "resort_71"),
                        ("StorageTanks", "storagetanks_99"), ("Desert", "desert_42")]:
        image = Image.open(folder / scene / f"{name}.jpg").convert("RGB")
        image.resize((480, 480), Image.LANCZOS).save(FIGURES / f"{name}.jpg", quality=90)


if __name__ == "__main__":
    label_curve()
    photos()
