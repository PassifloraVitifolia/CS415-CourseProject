"""Loads the test sets and the predictions of all runs that appear in the report."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation import Evaluator  # noqa: E402

META_COLUMNS = ["file", "scene", "scene_id", "split"]


def load_test_set(folder, overlaps):
    """Labels and scenes of the test images that show no ground seen in training."""
    meta = pd.read_csv(ROOT / folder / "metadata.csv")
    objects = [c for c in meta.columns if c not in META_COLUMNS]
    test = np.where(meta["split"] == "test")[0]
    keep = ~np.isin(test, pd.read_csv(ROOT / overlaps)["image"])
    train = meta[meta["split"] == "train"]
    table = train.groupby("scene_id")[objects].mean().to_numpy()
    targets, scenes = meta[objects].to_numpy()[test][keep], meta["scene_id"].to_numpy()[test][keep]
    return {"meta": meta, "objects": objects, "index": test[keep], "keep": keep, "targets": targets,
            "scenes": scenes, "table": table, "evaluator": Evaluator(targets, scenes)}


def load_runs(keep, prefix=""):
    """{name: [probabilities of seed 0, 1, 2]}. Names start with m2/, rtx/ or dino/, the machine of the run."""
    runs = {}
    for path in sorted((ROOT / "results").glob(f"{prefix}*_test_object_probs.npy")):
        name, seed = path.name[: -len("_test_object_probs.npy")].rsplit("_seed", 1)
        if prefix or not name.startswith("ucm-"):
            runs.setdefault("m2/" + name, []).append(np.load(path)[keep])
    if not prefix:
        for machine in ["rtx", "dino"]:
            packed = np.load(ROOT / "report" / "data" / f"predictions_{machine}.npz")
            for key in sorted(packed.files):
                runs.setdefault(f"{machine}/" + key.rsplit("_seed", 1)[0], []).append(packed[key][keep])
    return runs
