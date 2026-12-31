"""Evaluation used in 06_final_results.ipynb: mAP, within-scene AUC and paired bootstrap intervals.

within-scene AUC: take two images of the same scene, one with the object and one without it. The metric is the share
of such pairs in which the image with the object gets the higher score. A model that only knows the scene gets 50.
"""

import numpy as np
import pandas as pd

from aidml import RESULTS_DIR


def group_ends(sorted_scores):
    """For every position of a sorted list, the last position with the same score."""
    ends = np.where(np.append(sorted_scores[1:] != sorted_scores[:-1], True))[0]
    return ends[np.searchsorted(ends, np.arange(len(sorted_scores)))]


class Evaluator:
    """Metrics on a fixed set of images. The AUC uses the labels in used, or, if it is not given,
    the labels with at least min_pairs same-scene pairs."""

    def __init__(self, targets, scenes, min_pairs=30, draws=1000, used=None):
        self.targets = targets.astype(bool)
        self.scenes = scenes
        same_scene = scenes[:, None] == scenes[None, :]
        self.pairs = []
        for j in range(targets.shape[1]):
            with_object, without = np.where(self.targets[:, j])[0], np.where(~self.targets[:, j])[0]
            a, b = np.where(same_scene[np.ix_(with_object, without)])
            self.pairs.append((with_object[a], without[b]))
        self.used = used or [j for j, (a, _) in enumerate(self.pairs) if len(a) >= min_pairs]
        # Bootstrap: images are drawn again with replacement inside every scene; a draw is a count per image.
        rng = np.random.default_rng(0)
        self.draws = np.zeros((draws, len(scenes)))
        for counts in self.draws:
            for scene in np.unique(scenes):
                members = np.where(scenes == scene)[0]
                np.add.at(counts, rng.choice(members, len(members)), 1)

    def mean_ap(self, probs, counts=None):
        """Images with the same score enter the precision together, as in scikit-learn."""
        counts = np.ones(len(probs)) if counts is None else counts
        values = []
        for j in range(probs.shape[1]):
            order = np.argsort(-probs[:, j], kind="stable")
            hits = counts[order] * self.targets[order, j]
            if hits.sum() > 0:
                precision = np.cumsum(hits) / np.maximum(np.cumsum(counts[order]), 1e-9)
                precision = precision[group_ends(probs[order, j])]
                values.append((precision * hits).sum() / hits.sum())
        return 100 * np.mean(values)

    def label_auc(self, probs, counts=None):
        """Within-scene AUC of every used label."""
        values = []
        for j in self.used:
            a, b = self.pairs[j]
            correct = (probs[a, j] > probs[b, j]) + 0.5 * (probs[a, j] == probs[b, j])
            weight = np.ones(len(a)) if counts is None else counts[a] * counts[b]
            values.append((correct * weight).sum() / weight.sum() if weight.sum() > 0 else np.nan)
        return 100 * np.array(values)

    def within_auc(self, probs, counts=None):
        return np.nanmean(self.label_auc(probs, counts))

    def bootstrap(self, runs):
        """mAP and within-scene AUC of every draw, averaged over the seeds; shape (2, draws).

        The same as calling mean_ap and within_auc for every draw, but computed for all draws at once.
        """
        results = []
        for probs in runs:
            precisions, aucs = [], []
            for j in range(probs.shape[1]):
                order = np.argsort(-probs[:, j], kind="stable")
                counts = self.draws[:, order]
                hits = counts * self.targets[order, j]
                precision = np.cumsum(hits, axis=1) / np.maximum(np.cumsum(counts, axis=1), 1e-9)
                precision = precision[:, group_ends(probs[order, j])]
                total = hits.sum(1)
                precisions.append(np.where(total > 0, (precision * hits).sum(1) / np.maximum(total, 1e-9), np.nan))
            for j in self.used:
                a, b = self.pairs[j]
                correct = (probs[a, j] > probs[b, j]) + 0.5 * (probs[a, j] == probs[b, j])
                weight = self.draws[:, a] * self.draws[:, b]
                total = weight.sum(1)
                aucs.append(np.where(total > 0, (weight @ correct) / np.maximum(total, 1e-9), np.nan))
            results.append([100 * np.nanmean(precisions, axis=0), 100 * np.nanmean(aucs, axis=0)])
        return np.mean(results, axis=0)


def load_probs(name, kind="test", seeds=(0, 1, 2)):
    """Predicted object probabilities of the finished seeds of one model."""
    paths = [RESULTS_DIR / f"{name}_seed{seed}_{kind}_object_probs.npy" for seed in seeds]
    return [np.load(path) for path in paths if path.exists()]


def score_table(evaluator, runs):
    """Mean and standard deviation over the seeds."""
    rows = {}
    for name, probs in runs.items():
        maps = [evaluator.mean_ap(p) for p in probs]
        aucs = [evaluator.within_auc(p) for p in probs]
        rows[name] = {"seeds": len(probs), "mAP": f"{np.mean(maps):.2f} ± {np.std(maps):.2f}",
                      "within-scene AUC": f"{np.mean(aucs):.2f} ± {np.std(aucs):.2f}"}
    return pd.DataFrame(rows).T


def difference_table(evaluator, runs, comparisons):
    """Difference of two models with a 95% interval, and in how many seeds the first one is better."""
    needed = {name for pair in comparisons for name in pair}
    boots = {name: evaluator.bootstrap(runs[name]) for name in needed}
    rows = {}
    for a, b in comparisons:
        row = {}
        for k, (title, metric) in enumerate([("mAP", evaluator.mean_ap), ("within-scene AUC", evaluator.within_auc)]):
            per_seed = np.array([metric(p) for p in runs[a]]) - np.array([metric(p) for p in runs[b]])
            low, high = np.percentile(boots[a][k] - boots[b][k], [2.5, 97.5])
            row[title] = per_seed.mean()
            row[f"{title} low"], row[f"{title} high"] = low, high
            row[f"{title} seeds better"] = f"{(per_seed > 0).sum()}/{len(per_seed)}"
        rows[f"{a} - {b}"] = row
    return pd.DataFrame(rows).T
