"""Shared code for the AID multi-label experiments: data loading, models, training and metrics."""

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, f1_score
from torchvision.models import ResNet50_Weights, resnet50

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
CHECKPOINT_DIR = Path("checkpoints")

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data

def load_data(folder=PROCESSED_DIR):
    """Load the cached images and labels created by 01_data_preparation.ipynb (or prepare_ucm.py)."""
    meta = pd.read_csv(folder / "metadata.csv")
    with open(folder / "labels.json") as f:
        names = json.load(f)
    objects = meta[names["objects"]].to_numpy(dtype=np.float32)
    return {
        "images": np.load(folder / "images_224.npy"),
        "meta": meta,
        "object_names": names["objects"],
        "scene_names": names["scenes"],
        "objects": np.nan_to_num(objects),        # 0 for images without object labels
        "has_objects": ~np.isnan(objects[:, 0]),  # True for the 3,000 multi-label images
        "scenes": meta["scene_id"].to_numpy(),
        "split": meta["split"].to_numpy(),
    }


def split_indices(data, name):
    return np.where(data["split"] == name)[0]


def scene_object_table(data, smoothing=1.0):
    """P(object | scene) estimated on the training split, shape (num_scenes, num_objects)."""
    train = split_indices(data, "train")
    num_scenes = len(data["scene_names"])
    counts = np.zeros((num_scenes, len(data["object_names"])))
    totals = np.zeros(num_scenes)
    for i in train:
        counts[data["scenes"][i]] += data["objects"][i]
        totals[data["scenes"][i]] += 1
    return (counts + smoothing) / (totals[:, None] + 2 * smoothing)


def reduce_labels(data, fraction, seed=0):
    """Keep the object labels of a fraction of the training images, the same fraction in every scene.

    The other training images keep only their scene label and become scene-only images like the 7,000 extra
    images. Validation and test images do not change. The subset is fixed (seed 0), so all models and seeds use
    the same labeled images.
    """
    rng = np.random.default_rng(seed)
    split = data["split"].copy()
    objects = data["objects"].copy()
    has_objects = data["has_objects"].copy()
    for scene in np.unique(data["scenes"]):
        idx = np.where((split == "train") & (data["scenes"] == scene))[0]
        dropped = rng.permutation(idx)[round(fraction * len(idx)):]
        split[dropped] = "extra"
        objects[dropped] = 0
        has_objects[dropped] = False
    return {**data, "split": split, "objects": objects, "has_objects": has_objects}


def hidden_label_indices(data, reduced):
    """Training images whose object labels were removed by reduce_labels.

    Their object labels are never used for training, so they serve as a development set for choosing a method
    without looking at the test images.
    """
    return np.where((data["split"] == "train") & (reduced["split"] == "extra"))[0]


def scene_batches(train_idx, extra_idx, scenes, batch_size, group_size=4):
    """Order of one epoch in which every batch holds small groups of labeled images from the same scene.

    The first half of a batch is labeled images (groups of up to group_size images per scene), the second half is
    scene-only images. Every labeled image appears once per epoch, as in the usual random order.
    """
    groups = []
    for scene in np.unique(scenes[train_idx]):
        members = np.random.permutation(train_idx[scenes[train_idx] == scene])
        groups += [members[i:i + group_size] for i in range(0, len(members), group_size)]
    labeled = np.concatenate([groups[i] for i in np.random.permutation(len(groups))])
    half = batch_size // 2
    batches = []
    for start in range(0, len(labeled), half):
        batches += [labeled[start:start + half], extra_idx[start:start + half]]
    return np.concatenate(batches)


def make_batch(images, idx, device, augment):
    """Convert uint8 images to a normalized float tensor. Augmentation: random 90-degree rotation and flip."""
    x = torch.from_numpy(images[idx]).to(device).permute(0, 3, 1, 2).float() / 255
    if augment:
        augmented = []
        for image in x:
            image = torch.rot90(image, random.randint(0, 3), dims=(1, 2))
            if random.random() < 0.5:
                image = image.flip(2)
            augmented.append(image)
        x = torch.stack(augmented)
    x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    return x.contiguous()


# ---------------------------------------------------------------- model

# Extensions of B1. The parts of the name say what is added to B1:
#   res       scene residual: the object head learns the residual on top of the scene prior
#   local     the object head also uses the strongest position of the feature map
#   rank      ranking loss on pairs of images from the same scene (an image with the object above one without it)
#   rankall   control: the same loss on pairs from all scenes
#   group     control: only the batch order of rank, without the loss
#   mix       mixup and label smoothing as in B0_reg
#   scenemix  as mix, but a labeled image is only mixed with a labeled image of the same scene
NEW_RUNS = ["B1_res", "B1_local", "B1_group", "B1_rank", "B1_rankall", "B1_mix", "B1_scenemix",
            "B1_res_mix", "B1_res_local", "B1_res_rank", "B1_local_rank", "B1_local_mix", "B1_local_scenemix",
            "B1_res_local_rank", "B1_res_local_group"]


def group_scenes(table, num_groups, restarts=50):
    """Split the scenes into groups of equal size so that scenes with similar objects are together.

    k-means on the rows of P(object | scene), but every group has the same number of places, and the scenes are
    assigned to the places with the smallest total distance. Returns the group of every scene.
    """
    rng = np.random.default_rng(0)
    size = len(table) // num_groups
    best_cost, best_groups = np.inf, None
    for _ in range(restarts):
        centers = table[rng.choice(len(table), num_groups, replace=False)]
        for _ in range(100):
            distance = ((table[:, None] - centers[None]) ** 2).sum(2)
            places = linear_sum_assignment(np.repeat(distance, size, axis=1))[1]
            groups = places // size
            new_centers = np.stack([table[groups == k].mean(0) for k in range(num_groups)])
            if np.allclose(new_centers, centers):
                break
            centers = new_centers
        cost = ((table - centers[groups]) ** 2).sum()
        if cost < best_cost:
            best_cost, best_groups = cost, groups
    return best_groups


class RoutedExperts(nn.Module):
    """B3: B1 with low-rank experts on the object head, routed by the predicted scene.

    logits = W h + b + sum_k g_k (A_k B_k h + c_k). The gate g_k is the predicted probability of the scenes of group
    k. The object loss does not train the scene head through the gate. A_k and c_k start at zero, so B3 starts as B1.
    With groups=None the gate is a softmax layer on the features instead (B3_free).
    """

    residual = False

    def __init__(self, num_objects, num_scenes, num_experts, groups=None, rank=4, pretrained=True):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.object_head = nn.Linear(2048, num_objects)
        self.scene_head = nn.Linear(2048, num_scenes)
        self.prior_table = None
        self.expert_a = nn.Parameter(torch.zeros(num_experts, num_objects, rank))
        self.expert_b = nn.Parameter(torch.empty(num_experts, rank, 2048).uniform_(-1, 1) / 2048**0.5)
        self.expert_bias = nn.Parameter(torch.zeros(num_experts, num_objects))
        if groups is None:
            self.gate = nn.Linear(2048, num_experts)
        else:
            self.gate = None
            self.register_buffer("scene_to_group", F.one_hot(torch.tensor(groups), num_experts).float())
        self.balance_loss = 0.0

    def forward(self, x):
        features = self.backbone(x)
        scene_logits = self.scene_head(features)
        if self.gate is None:
            gate = scene_logits.softmax(dim=1).detach() @ self.scene_to_group
        else:
            gate = self.gate(features).softmax(dim=1)
            # Shazeer et al. (2017): squared coefficient of variation of the total gate weight of the experts.
            load = gate.sum(0)
            self.balance_loss = load.var() / load.mean() ** 2
        changes = torch.einsum("kor,krd,nd->nko", self.expert_a, self.expert_b, features) + self.expert_bias
        object_logits = self.object_head(features) + (gate[:, :, None] * changes).sum(1)
        return object_logits, scene_logits


class MultiLabelNet(nn.Module):
    """ResNet-50 with an object head and, optionally, a scene head and a scene prior.

    B0: object head only.
    B1: object head + scene head (multi-task).
    B2: B1 + the scene prior added to the object logits.
    residual (needs a prior table): the scene prior is added with a fixed weight of 1, so the object head only has
    to learn what the scene does not explain. In training the prior comes from the true scene, at test time from
    the predicted scene.
    local: the object head is applied at every position of the last feature map, and the image logit is the average
    of the mean and the maximum over the positions, so a small object can decide the logit.
    Control runs use the architecture of B0 (B0_long, B0_reg) or B1 (B1_noextra, B1_shuffled), see run_experiment.
    """

    def __init__(self, num_objects, num_scenes=0, prior_table=None, pretrained=True, residual=False, local=False):
        super().__init__()
        self.residual = residual
        self.local = local
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.object_head = nn.Linear(2048, num_objects)
        self.scene_head = nn.Linear(2048, num_scenes) if num_scenes > 0 else None
        if prior_table is not None:
            self.register_buffer("prior_table", torch.tensor(prior_table, dtype=torch.float32))
            if not residual:
                self.prior_weight = nn.Parameter(torch.zeros(num_objects))
        else:
            self.prior_table = None

    def feature_map(self, x):
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        return net.layer4(net.layer3(net.layer2(net.layer1(x))))

    def forward(self, x, true_prior=None):
        if self.local:
            positions = self.feature_map(x).flatten(2).transpose(1, 2)  # (images, 49 positions, 2048)
            features = positions.mean(1)
            object_logits = (self.object_head(features) + self.object_head(positions).amax(1)) / 2
        else:
            features = self.backbone(x)
            object_logits = self.object_head(features)
        scene_logits = self.scene_head(features) if self.scene_head is not None else None
        if self.prior_table is not None:
            # The scene head is trained only by the scene loss, so its output is detached here.
            scene_probs = scene_logits.softmax(dim=1).detach()
            prior = scene_probs @ self.prior_table
            if self.residual and true_prior is not None:
                prior = true_prior
            weight = 1.0 if self.residual else self.prior_weight
            object_logits = object_logits + weight * torch.logit(prior)
        return object_logits, scene_logits


def build_model(model_name, data, pretrained=True):
    num_objects = len(data["object_names"])
    num_scenes = len(data["scene_names"])
    if model_name in ["B0", "B0_long", "B0_reg"]:
        return MultiLabelNet(num_objects, pretrained=pretrained)
    if model_name in ["B1", "B1_noextra", "B1_shuffled"]:
        return MultiLabelNet(num_objects, num_scenes, pretrained=pretrained)
    if model_name == "B2":
        return MultiLabelNet(num_objects, num_scenes, scene_object_table(data), pretrained=pretrained)
    if model_name in ["B3", "B3_shuffled", "B3_free", "B3_K10", "B3_K30"]:
        num_experts = {"B3_K10": 10, "B3_K30": 30}.get(model_name, 6)
        groups = group_scenes(scene_object_table(data), num_experts) if model_name != "B3_free" else None
        if model_name == "B3_shuffled":
            groups = np.random.default_rng(torch.initial_seed()).permutation(groups)
        return RoutedExperts(num_objects, num_scenes, num_experts, groups, pretrained=pretrained)
    if model_name in NEW_RUNS:
        parts = model_name.split("_")
        table = scene_object_table(data) if "res" in parts else None
        return MultiLabelNet(num_objects, num_scenes, table, pretrained, residual="res" in parts,
                             local="local" in parts)
    raise ValueError(model_name)


# ---------------------------------------------------------------- metrics

def compute_metrics(probs, targets, threshold=0.5):
    """mAP and the example-based scores used by Hua et al. (2020)."""
    targets = targets.astype(bool)
    preds = probs >= threshold

    per_label_ap = [average_precision_score(targets[:, j], probs[:, j]) if targets[:, j].any() else np.nan
                    for j in range(targets.shape[1])]

    tp = (preds & targets).sum(1)
    precision = tp / np.maximum(preds.sum(1), 1)
    recall = tp / np.maximum(targets.sum(1), 1)

    def f_beta(beta):
        denom = beta**2 * precision + recall
        return np.where(denom > 0, (1 + beta**2) * precision * recall / np.where(denom > 0, denom, 1), 0)

    return {
        "mAP": float(np.nanmean(per_label_ap)),
        "example_F1": float(f_beta(1).mean()),
        "example_F2": float(f_beta(2).mean()),
        "example_precision": float(precision.mean()),
        "example_recall": float(recall.mean()),
        "macro_F1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "per_label_AP": [float(a) for a in per_label_ap],
    }


def within_scene_auc(probs, targets, scenes):
    """AUC of every label computed only on pairs of images from the same scene.

    It is the share of (image with the object, image without it) pairs of the same scene in which the image with
    the object gets the higher score. A predictor that only knows the scene gets 0.5.
    """
    same_scene = scenes[:, None] == scenes[None, :]
    aucs = []
    for j in range(targets.shape[1]):
        with_object = np.where(targets[:, j] == 1)[0]
        without = np.where(targets[:, j] == 0)[0]
        difference = probs[with_object, j][:, None] - probs[without, j][None, :]
        pairs = same_scene[np.ix_(with_object, without)]
        correct = (difference > 0) + 0.5 * (difference == 0)
        aucs.append(correct[pairs].mean() if pairs.any() else np.nan)
    return np.array(aucs)


# ---------------------------------------------------------------- training

def ranking_loss(logits, targets, scenes, same_scene_only):
    """Mean of log(1 + exp(z_without - z_with)) over pairs of images that differ in an object."""
    pairs = (targets[:, None] == 1) & (targets[None, :] == 0)
    if same_scene_only:
        pairs = pairs & (scenes[:, None] == scenes[None, :])[:, :, None]
    pairs = pairs.float()
    loss = F.softplus(logits[None, :] - logits[:, None])
    return (loss * pairs).sum() / pairs.sum().clamp(min=1)


def mixing_partners(mask, scenes, same_scene):
    """Mixup partner of every image: labeled images are mixed with labeled ones, scene-only with scene-only.

    With same_scene, labeled images are mixed with labeled images of the same scene.
    """
    partners = torch.arange(len(mask))
    groups = [torch.where(~mask)[0]]
    if same_scene:
        groups += [torch.where(mask & (scenes == scene))[0] for scene in scenes[mask].unique()]
    else:
        groups.append(torch.where(mask)[0])
    for group in groups:
        partners[group] = group[torch.randperm(len(group))]
    return partners


@torch.no_grad()
def predict(model, data, idx, device, batch_size=64):
    model.eval()
    object_probs, scene_probs = [], []
    for start in range(0, len(idx), batch_size):
        x = make_batch(data["images"], idx[start:start + batch_size], device, augment=False)
        object_logits, scene_logits = model(x)
        object_probs.append(torch.sigmoid(object_logits).cpu())
        if scene_logits is not None:
            scene_probs.append(scene_logits.softmax(dim=1).cpu())
    object_probs = torch.cat(object_probs).numpy()
    scene_probs = torch.cat(scene_probs).numpy() if scene_probs else None
    return object_probs, scene_probs


def train_model(model, data, config, use_scene_loss, device):
    """Train with BCE on object labels (+ cross-entropy on scene labels). Keeps the epoch with the best val mAP.

    Optional regularization (off unless set in config): mixup with parameter config["mixup_alpha"] and label
    smoothing config["label_smoothing"] for the object targets.
    """
    train_idx = split_indices(data, "train")
    extra_idx = split_indices(data, "extra")
    val_idx = split_indices(data, "val")
    num_extra = min(int(config["extra_ratio"] * len(train_idx)), len(extra_idx)) if use_scene_loss else 0

    head_params = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": config["lr"]},
        {"params": head_params, "lr": config["head_lr"]},
    ], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    objects = torch.from_numpy(data["objects"])
    has_objects = torch.from_numpy(data["has_objects"])
    scenes = torch.from_numpy(data["scenes"])

    mixup_alpha = config.get("mixup_alpha", 0)
    smoothing = config.get("label_smoothing", 0)
    rank_weight = config.get("rank_weight", 0)

    history, best_map, best_state = [], -1.0, None
    for epoch in range(1, config["epochs"] + 1):
        start_time = time.time()
        model.train()
        # Every epoch uses all multi-label training images; scene-only images are resampled each epoch.
        epoch_idx = np.concatenate([train_idx, np.random.choice(extra_idx, num_extra, replace=False)])
        if config.get("scene_batches"):
            epoch_idx = scene_batches(train_idx, epoch_idx[len(train_idx):], data["scenes"], config["batch_size"])
        else:
            np.random.shuffle(epoch_idx)

        total_object_loss, total_scene_loss, num_batches = 0.0, 0.0, 0
        for start in range(0, len(epoch_idx), config["batch_size"]):
            idx = epoch_idx[start:start + config["batch_size"]]
            x = make_batch(data["images"], idx, device, augment=True)
            targets = objects[idx].to(device)
            mask = has_objects[idx].to(device)
            batch_scenes = scenes[idx].to(device)

            # Mixup: blend every image with another image of the batch, and their labels with the same weight.
            mix, order = 1.0, torch.arange(len(idx), device=device)
            if mixup_alpha > 0:
                mix = float(np.random.beta(mixup_alpha, mixup_alpha))
                if config.get("mixup_partner"):
                    order = mixing_partners(has_objects[idx], scenes[idx], config["mixup_partner"] == "scene")
                    order = order.to(device)
                else:
                    order = torch.randperm(len(idx)).to(device)
                x = mix * x + (1 - mix) * x[order]
                targets = mix * targets + (1 - mix) * targets[order]
                mask = mask & mask[order]
            # Label smoothing: targets 0 and 1 become eps / 2 and 1 - eps / 2.
            targets = targets * (1 - smoothing) + smoothing / 2

            if model.residual:
                # The prior of the true scene; a mixed image gets the mixed prior of its two scenes.
                prior = model.prior_table[batch_scenes]
                prior = mix * prior + (1 - mix) * prior[order]
                object_logits, scene_logits = model(x, prior)
            else:
                object_logits, scene_logits = model(x)
            object_loss = torch.tensor(0.0, device=device)
            if mask.any():
                object_loss = F.binary_cross_entropy_with_logits(object_logits[mask], targets[mask])
                if rank_weight > 0:
                    object_loss = object_loss + rank_weight * ranking_loss(
                        object_logits[mask], targets[mask], batch_scenes[mask], config["rank_pairs"] == "scene")
            scene_loss = torch.tensor(0.0, device=device)
            if use_scene_loss:
                scene_loss = mix * F.cross_entropy(scene_logits, batch_scenes)
                if mix < 1:
                    scene_loss = scene_loss + (1 - mix) * F.cross_entropy(scene_logits, batch_scenes[order])
            loss = object_loss + config["scene_loss_weight"] * scene_loss
            if getattr(model, "gate", None) is not None:
                loss = loss + 0.1 * model.balance_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_object_loss += object_loss.item()
            total_scene_loss += scene_loss.item()
            num_batches += 1
        scheduler.step()

        val_probs, _ = predict(model, data, val_idx, device)
        val_map = compute_metrics(val_probs, data["objects"][val_idx])["mAP"]
        history.append({
            "epoch": epoch,
            "object_loss": total_object_loss / num_batches,
            "scene_loss": total_scene_loss / num_batches,
            "val_mAP": val_map,
            "seconds": time.time() - start_time,
        })
        print(f"epoch {epoch:2d} | object loss {history[-1]['object_loss']:.4f} | "
              f"scene loss {history[-1]['scene_loss']:.4f} | val mAP {val_map:.4f} | {history[-1]['seconds']:.0f} s")
        if val_map > best_map:
            best_map = val_map
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state)
    return history


def run_experiment(model_name, seed, data, config, device):
    """Train one model with one seed, evaluate it on the test split and save everything."""
    RESULTS_DIR.mkdir(exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    run_name = f"{model_name}_seed{seed}"
    print(f"--- {run_name} ---")

    set_seed(seed)

    # Runs on the UC Merced dataset are named like "ucm-B1_labels25" (data comes from prepare_ucm.py).
    model_name = model_name.removeprefix("ucm-")

    # Reduced-label runs are named like "B1_labels25": B1 trained with 25% of the object labels.
    model_name, _, label_percent = model_name.partition("_labels")
    train_data = reduce_labels(data, int(label_percent) / 100) if label_percent else data

    # Control runs. B0_long: B0 trained for twice as many epochs, so it sees as many images as B1.
    # B0_reg: B0 with stronger regularization (mixup and label smoothing).
    # B1_noextra: no scene-only images, so B1 sees exactly the images of B0.
    # B1_shuffled: the scene labels of all training images are randomly permuted, so the scene head
    # gets the same amount of data and supervision as B1 but no real scene information.
    if model_name == "B0_long":
        config = {**config, "epochs": 2 * config["epochs"]}
    if model_name == "B0_reg":
        config = {**config, "mixup_alpha": 0.2, "label_smoothing": 0.1}
    if model_name == "B1_noextra":
        config = {**config, "extra_ratio": 0.0}
    if model_name == "B1_shuffled":
        used = np.concatenate([split_indices(train_data, "train"), split_indices(train_data, "extra")])
        scenes = train_data["scenes"].copy()
        scenes[used] = np.random.permutation(scenes[used])
        train_data = {**train_data, "scenes": scenes}
        print(f"scene labels unchanged after shuffling: {(scenes[used] == data['scenes'][used]).mean():.1%}")

    # Extensions of B1, see NEW_RUNS.
    if model_name in NEW_RUNS:
        parts = model_name.split("_")
        if "mix" in parts or "scenemix" in parts:
            config = {**config, "mixup_alpha": 0.2, "label_smoothing": 0.1,
                      "mixup_partner": "scene" if "scenemix" in parts else "any"}
        if "rank" in parts or "rankall" in parts:
            config = {**config, "rank_weight": 0.5, "rank_pairs": "scene" if "rank" in parts else "all"}
        if {"rank", "rankall", "group", "scenemix"} & set(parts):
            config = {**config, "scene_batches": True}

    # The model is built from train_data, so the scene prior of B2 only uses the labeled training images.
    model = build_model(model_name, train_data, pretrained=config["pretrained"]).to(device)
    history = train_model(model, train_data, config, use_scene_loss=not model_name.startswith("B0"),
                          device=device)

    test_idx = split_indices(data, "test")
    object_probs, scene_probs = predict(model, data, test_idx, device)
    metrics = compute_metrics(object_probs, data["objects"][test_idx])
    if scene_probs is not None:
        metrics["scene_accuracy"] = float((scene_probs.argmax(1) == data["scenes"][test_idx]).mean())
    if model.prior_table is not None and not model.residual:
        metrics["prior_weight"] = model.prior_weight.detach().cpu().tolist()

    np.save(RESULTS_DIR / f"{run_name}_test_object_probs.npy", object_probs)
    if scene_probs is not None:
        np.save(RESULTS_DIR / f"{run_name}_test_scene_probs.npy", scene_probs)
    if label_percent:
        dev_probs, _ = predict(model, data, hidden_label_indices(data, train_data), device)
        np.save(RESULTS_DIR / f"{run_name}_dev_object_probs.npy", dev_probs)
    if seed in config.get("checkpoint_seeds", [seed]):
        torch.save(model.state_dict(), CHECKPOINT_DIR / f"{run_name}.pt")
    with open(RESULTS_DIR / f"{run_name}.json", "w") as f:
        json.dump({"model": run_name.rsplit("_seed", 1)[0], "seed": seed, "config": config,
                   "test_metrics": metrics, "history": history}, f, indent=2)
    print(f"test mAP {metrics['mAP']:.4f} | example F1 {metrics['example_F1']:.4f}")
    return metrics


# ---------------------------------------------------------------- notebook helpers

def run_all(model_name, seeds, data, config, device):
    """Run every seed of one model. Runs whose result file already exists are skipped."""
    for seed in seeds:
        if (RESULTS_DIR / f"{model_name}_seed{seed}.json").exists():
            print(f"{model_name}_seed{seed} already done, skipped")
            continue
        run_experiment(model_name, seed, data, config, device)


def load_runs(model_name):
    return [json.load(open(path)) for path in sorted(RESULTS_DIR.glob(f"{model_name}_seed*.json"))]


def plot_history(model_name):
    """Training curves of all seeds of one model."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.2))
    for run in load_runs(model_name):
        history = pd.DataFrame(run["history"])
        label = f"seed {run['seed']}"
        axes[0].plot(history["epoch"], history["object_loss"], label=label)
        axes[1].plot(history["epoch"], history["scene_loss"], label=label)
        axes[2].plot(history["epoch"], history["val_mAP"], label=label)
    for ax, title in zip(axes, ["object loss (train)", "scene loss (train)", "mAP (validation)"]):
        ax.set_title(f"{model_name}: {title}")
        ax.set_xlabel("epoch")
        ax.legend()
    plt.tight_layout()
    plt.show()
