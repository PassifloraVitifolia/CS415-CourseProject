"""Every number of the report: scores.csv (mean and standard deviation), differences.csv (95% intervals) and
scene_facts.csv (what the scene alone explains).

    python report/scripts/report_numbers.py
"""

import numpy as np
import pandas as pd

from report_data import ROOT, Evaluator, load_runs, load_test_set

FRACTIONS = ["_labels10", "_labels25", "_labels50", ""]


def scores(evaluator, runs):
    rows = {}
    for name, probs in runs.items():
        maps, aucs = [evaluator.mean_ap(p) for p in probs], [evaluator.within_auc(p) for p in probs]
        rows[name] = {"seeds": len(probs), "mAP": np.mean(maps), "mAP std": np.std(maps),
                      "AUC": np.mean(aucs), "AUC std": np.std(aucs)}
    return pd.DataFrame(rows).T


def differences(evaluator, runs, pairs):
    boots = {name: evaluator.bootstrap(runs[name]) for name in {n for pair in pairs for n in pair}}
    rows = {}
    for a, b in pairs:
        row = {}
        for k, (title, metric) in enumerate([("mAP", evaluator.mean_ap), ("AUC", evaluator.within_auc)]):
            seeds = np.array([metric(p) for p in runs[a]]) - np.array([metric(p) for p in runs[b]])
            low, high = np.percentile(boots[a][k] - boots[b][k], [2.5, 97.5])
            row.update({title: seeds.mean(), title + " low": low, title + " high": high,
                        title + " seeds": (seeds > 0).sum()})
        rows[f"{a} - {b}"] = row
    return pd.DataFrame(rows).T


def scene_facts(aid, runs):
    """How much of the test set can be answered from the scene alone, and how often models follow the scene."""
    evaluator, targets, typical = aid["evaluator"], aid["targets"].astype(bool), aid["table"][aid["scenes"]] > 0.5
    all_pairs = sum(int(targets[:, j].sum() * (~targets[:, j]).sum()) for j in range(targets.shape[1]))
    lookup = aid["table"][aid["scenes"]]
    facts = {"positive-negative pairs": all_pairs,
             "share of them inside one scene (%)": 100 * sum(len(a) for a, _ in evaluator.pairs) / all_pairs,
             "mAP of P(o|s) of the true scene": evaluator.mean_ap(lookup),
             "within-scene AUC of P(o|s)": evaluator.within_auc(lookup),
             "image-label pairs that contradict the scene": (typical != targets).sum(),
             "image-label pairs that agree with the scene": (typical == targets).sum()}
    against = typical != targets
    correct = {n: np.mean([(p >= 0.5) == targets for p in runs[n]], 0) for n in
               ["rtx/B0_labels25", "rtx/B1_labels25", "rtx/B1_res_labels25", "rtx/B0", "rtx/B1", "rtx/B1_res"]}
    for name, c in correct.items():
        facts[f"accuracy (%) on contradicting pairs, {name}"] = 100 * c[against].mean()
        facts[f"accuracy (%) on agreeing pairs, {name}"] = 100 * c[~against].mean()
    for a, b in [("rtx/B1_res_labels25", "rtx/B0"), ("rtx/B1_res", "rtx/B0"), ("rtx/B1", "rtx/B0"),
                 ("rtx/B1_res_labels25", "rtx/B0_labels25")]:
        gain = ((correct[a] - correct[b]) * against).sum(1)
        draws = 100 * (evaluator.draws @ gain) / (evaluator.draws @ against.sum(1))
        low, high = np.percentile(draws, [2.5, 97.5])
        facts[f"contradicting pairs, {a} - {b}"] = 100 * gain.sum() / against.sum()
        facts[f"contradicting pairs, {a} - {b}, low"], facts[f"contradicting pairs, {a} - {b}, high"] = low, high
    return pd.Series(facts, name="value")


def main():
    out = ROOT / "report" / "data"
    aid = load_test_set("data/processed", "results/overlaps_aid.csv")
    runs = load_runs(aid["keep"])
    pairs = []
    for f in FRACTIONS:
        pairs += [(f"rtx/B1{f}", f"rtx/B0{f}"), (f"rtx/B1_res{f}", f"rtx/B1{f}"), (f"rtx/B1_res{f}", f"rtx/B0{f}"),
                  (f"rtx/B1_res448{f}", f"rtx/B1_448{f}"), (f"rtx/B1_448{f}", f"rtx/B0_448{f}"),
                  (f"rtx/B0_448{f}", f"rtx/B0{f}"), (f"rtx/B1_res448{f}", f"rtx/B1_res{f}"),
                  (f"rtx/B1_res{f}", "rtx/B0"), (f"rtx/B1_res448{f}", "rtx/B0_448"), (f"rtx/B1{f}", "rtx/B0"),
                  (f"m2/B1{f}", f"m2/B0{f}"), (f"m2/B1_res{f}", f"m2/B1{f}"), (f"m2/B1_res{f}", "m2/B0")]
    pairs += [("rtx/B0", "rtx/B0_labels25")]
    for f in ["_labels25", ""]:
        pairs += [(f"m2/{a}{f}", f"m2/{b}{f}") for a, b in
                  [("B0_long", "B0"), ("B0_reg", "B0"), ("B1_noextra", "B0"), ("B1", "B1_noextra"), ("B1", "B0_long"),
                   ("B1", "B0_reg"), ("B2", "B1"), ("B3", "B1"), ("B3", "B2"), ("B3", "B3_shuffled"),
                   ("B1_mix", "B1"), ("B1_res", "B2"), ("B1_res", "B3")]]
        pairs += [(f"dino/B1_dino{f}", f"dino/B0_dino{f}"), (f"dino/B0_dino{f}", f"rtx/B0{f}"),
                  (f"dino/B0_dino{f}", f"m2/B0{f}"), (f"dino/B0_dino{f}", f"rtx/B1_res{f}"),
                  (f"dino/B0_dino{f}", f"rtx/B1_res448{f}")]
    pairs += [("m2/B1", "m2/B1_shuffled"), ("rtx/B1_pl_labels25", "rtx/B1_labels25"),
              ("rtx/B1_x4_labels25", "rtx/B1_labels25"), ("rtx/B1_pl448_labels25", "rtx/B1_labels25"),
              ("rtx/B0_seq_labels25", "rtx/B1_labels25"), ("rtx/B1_seq_labels25", "rtx/B1_labels25")]
    pairs = [p for p in dict.fromkeys(pairs) if p[0] != p[1]]
    ucm = load_test_set("data/ucm", "results/overlaps_ucm.csv")
    ucm_runs = load_runs(ucm["keep"], "ucm-")
    ucm_pairs = [("B1_labels25", "B0_labels25"), ("B1_res_labels25", "B1_labels25"), ("B1_res_labels25", "B0_labels25"),
                 ("B0_reg_labels25", "B0_labels25"), ("B1_res_labels25", "B0"), ("B0", "B0_labels25")]
    ucm_pairs = [("m2/ucm-" + a, "m2/ucm-" + b) for a, b in ucm_pairs]
    # UC Merced once more without water, which has only 32 same-scene pairs.
    used = [j for j in ucm["evaluator"].used if ucm["objects"][j] != "water"]
    no_water = differences(Evaluator(ucm["targets"], ucm["scenes"], used=used), ucm_runs, ucm_pairs)
    no_water.index += " (AUC without water)"
    pd.concat([scores(aid["evaluator"], runs), scores(ucm["evaluator"], ucm_runs)]).round(5).to_csv(out / "scores.csv")
    pd.concat([differences(aid["evaluator"], runs, pairs),
               differences(ucm["evaluator"], ucm_runs, ucm_pairs), no_water]).round(5).to_csv(out / "differences.csv")
    scene_facts(aid, runs).round(5).to_csv(out / "scene_facts.csv")
    print("test images:", len(aid["index"]), "AID,", len(ucm["index"]), "UC Merced")


if __name__ == "__main__":
    main()
