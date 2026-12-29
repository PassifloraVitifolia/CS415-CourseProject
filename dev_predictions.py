"""Object probabilities of the finished 25% runs on the 1,620 training images whose object labels were hidden.

The labels of these images were not used for training, so they give a larger evaluation set than the 240 validation
images. New runs save these predictions themselves; this script adds them for the runs trained before.
"""

import numpy as np
import torch

from aidml import (CHECKPOINT_DIR, RESULTS_DIR, build_model, get_device, hidden_label_indices, load_data, predict,
                   reduce_labels)

device = get_device()
data = load_data()
reduced = reduce_labels(data, 0.25)
dev = hidden_label_indices(data, reduced)
print(len(dev), "images")

for path in sorted(CHECKPOINT_DIR.glob("*_labels25_seed*.pt")):
    out = RESULTS_DIR / f"{path.stem}_dev_object_probs.npy"
    if out.exists():
        continue
    model = build_model(path.stem.split("_labels")[0], reduced, pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    np.save(out, predict(model, data, dev, device)[0])
    print(path.stem, flush=True)
