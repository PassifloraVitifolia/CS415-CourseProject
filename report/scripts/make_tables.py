"""Prints the rows of the result tables of the report as LaTeX, from the files written by report_numbers.py.

    python report/scripts/make_tables.py
"""

import numpy as np
import pandas as pd

from report_data import ROOT, load_runs, load_test_set

DATA = ROOT / "report" / "data"
scores = pd.read_csv(DATA / "scores.csv", index_col=0)
gains = pd.read_csv(DATA / "differences.csv", index_col=0)
BUDGETS = {"10": "_labels10", "25": "_labels25", "50": "_labels50", "100": ""}


def score(name, metric, best=False):
    row = scores.loc[name]
    value = f"{row[metric]:.2f}"
    value = rf"\textbf{{{value}}}" if best else value
    return rf"{value}\,{{\scriptsize$\pm${row[metric + ' std']:.2f}}}"


def gain(a, b, metric):
    row = gains.loc[f"{a} - {b}"]
    clear = row[metric + " low"] > 0 or row[metric + " high"] < 0
    value = f"{row[metric]:+.2f}"
    text = rf"\mathbf{{{value}}}" if clear else value
    return f"${text}$ [${row[metric + ' low']:.2f}$, ${row[metric + ' high']:.2f}$]"


def main_table():
    models = [("B0", "B0"), ("B1", "B1"), ("SceneRes", "B1_res"), ("B0, 448", "B0_448"), ("B1, 448", "B1_448"),
              ("SceneRes, 448", "B1_res448")]
    for metric in ["mAP", "AUC"]:
        best = {b: max(scores.loc[f"rtx/{n}{b}", metric] for _, n in models) for b in BUDGETS.values()}
        for label, name in models:
            cells = [score(f"rtx/{name}{b}", metric, scores.loc[f"rtx/{name}{b}", metric] == best[b])
                     for b in BUDGETS.values()]
            print(label, "&", " & ".join(cells), r"\\")
        print(r"\midrule")


def gain_table():
    blocks = [("B1 $-$ B0", "B1", "B0", None), ("SceneRes $-$ B1", "B1_res", "B1", None),
              ("SceneRes $-$ B0 with all labels", "B1_res", "B0", "")]
    for title, a, b, fixed in blocks:
        print(rf"\multicolumn{{3}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for budget, ending in BUDGETS.items():
            if fixed == "" and budget == "100":
                continue
            x, y = f"rtx/{a}{ending}", f"rtx/{b}{ending if fixed is None else fixed}"
            print(rf"{budget}\% & {gain(x, y, 'mAP')} & {gain(x, y, 'AUC')} \\")


def control_table():
    aid = [("B0", "B0"), ("B0\\_long", "B0_long"), ("B0\\_reg", "B0_reg"), ("B1\\_noextra", "B1_noextra"),
           ("B1", "B1"), ("B2", "B2"), ("B3", "B3"), ("B3\\_shuffled", "B3_shuffled"), ("SceneRes", "B1_res"),
           ("B1\\_mixup", "B1_mix")]
    dino = [("B0", "B0_dino"), ("B1", "B1_dino")]
    ucm = [("B0", "ucm-B0"), ("B1", "ucm-B1"), ("SceneRes", "ucm-B1_res")]
    for machine, models in [("m2", aid), ("dino", dino), ("m2", ucm)]:
        columns = [("_labels25", "mAP"), ("_labels25", "AUC"), ("", "mAP"), ("", "AUC")]
        best = {c: max(scores[c[1]].get(f"{machine}/{n}{c[0]}", 0) for _, n in models) for c in columns}
        for label, name in models:
            cells = []
            for ending, metric in columns:
                key = f"{machine}/{name}{ending}"
                cells.append(score(key, metric, scores.loc[key, metric] == best[(ending, metric)])
                             if key in scores.index else "--")
            print(label, "&", " & ".join(cells), r"\\")
        print(r"\midrule")


def example_table():
    aid = load_test_set("data/processed", "results/overlaps_aid.csv")
    runs = load_runs(aid["keep"])
    files = aid["meta"]["file"].to_numpy()[aid["index"]]
    for letter, name, objects in [("(a)", "port_96", ["sea", "ship"]), ("(b)", "resort_71", ["ship", "dock"]),
                                  ("(c)", "storagetanks_99", ["buildings"]), ("(d)", "desert_42", ["pavement"])]:
        i = next(k for k, f in enumerate(files) if f.endswith(f"/{name}.jpg"))
        for n, o in enumerate(objects):
            j = aid["objects"].index(o)
            values = [np.mean([p[i, j] for p in runs[r]]) for r in
                      ["rtx/B0_labels25", "rtx/B1_res_labels25", "rtx/B0"]]
            print(" & ".join([letter if n == 0 else "", o, "yes" if aid["targets"][i, j] else "no"]
                             + [f"{v:.2f}" for v in values]) + r" \\")


if __name__ == "__main__":
    main_table()
    print()
    gain_table()
    print()
    control_table()
    print()
    example_table()
