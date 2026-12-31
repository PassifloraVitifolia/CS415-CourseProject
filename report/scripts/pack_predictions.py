"""Collect the test predictions of the runs that were trained on other machines into two small files.

    python report/scripts/pack_predictions.py <results_rtx/results> <dinov2 results>
"""

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data"

for folder, target in zip(sys.argv[1:], ["predictions_rtx.npz", "predictions_dino.npz"]):
    ending = "_test_object_probs.npy"
    files = sorted(Path(folder).glob("*" + ending))
    np.savez_compressed(OUT / target, **{f.name[: -len(ending)]: np.load(f).astype(np.float32) for f in files})
    print(target, len(files), "runs")
