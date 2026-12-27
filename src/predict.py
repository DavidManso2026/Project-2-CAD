"""
Inference with test-time augmentation (TTA) for trained runs.

TTA = predict the same image under several transformations and average the probabilities. The models were trained
with horizontal / vertical flips and 90-degree rotations, so the 8 symmetries of the square (dihedral group D4) are
"seen" transformations: a dermoscopic lesion has no canonical orientation.
"""
import json
from pathlib import Path

import numpy as np
import torch

from src.config import TASKS
from src.data import GpuLoader
from src.models import create_model, model_data_config
from src.train import amp_dtype

# (number of 90-degree rotations, horizontal flip) for the 8 D4 views; view 0 = original image
D4_VIEWS = [(k, f) for f in (False, True) for k in range(4)]


def _view(x, k, flip):
    if flip:
        x = torch.flip(x, dims=(3,))
    if k:
        x = torch.rot90(x, k, dims=(2, 3))
    return x


def load_run(run_dir, device="cuda"):
    """Re-creates the model of a training run and loads its best weights. Returns (model, config dict)."""
    run_dir = Path(run_dir)
    cfg = json.load(open(run_dir / "summary.json"))["config"]
    model = create_model(cfg["model"], num_classes=len(TASKS[cfg.get("task", "binary")]["class_names"]), pretrained=False, img_size=cfg["img_size"],
                         drop_rate=cfg["drop_rate"], drop_path_rate=cfg["drop_path_rate"])
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.to(device).eval().to(memory_format=torch.channels_last)
    return model, cfg


@torch.no_grad()
def predict_views(run_dir, split="val", views=D4_VIEWS, batch_size=64):
    """
    Softmax probabilities of a run on a split for every TTA view.
    Returns an array (N, n_views, n_classes); [:, 0] is the plain prediction, .mean(1) the TTA prediction.
    """
    model, cfg = load_run(run_dir)
    norm = model_data_config(model)
    loader = GpuLoader(split, batch_size, False, cfg["img_size"], **norm, variant=cfg["variant"],
                       cache_size=cfg["cache_size"], task=cfg.get("task", "binary"))
    out = []
    for x, _ in loader:
        per_view = []
        for k, flip in views:
            with torch.autocast("cuda", dtype=amp_dtype()):
                logits = model(_view(x, k, flip).contiguous(memory_format=torch.channels_last))
            per_view.append(logits.float().softmax(1))
        out.append(torch.stack(per_view, 1).cpu())
    loader.release()
    del model
    torch.cuda.empty_cache()
    return torch.cat(out).numpy()
