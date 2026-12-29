"""
Project-wide paths and constants.  Import from anywhere with:  from src.config import *
"""
from pathlib import Path

ROOT_DIR    = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
CACHE_DIR   = DATASET_DIR / "cache"          # resized uint8 arrays (.npy), built once
RESULTS_DIR = ROOT_DIR / "results"

# ---------------------------------------------------------------------------
# Challenge 1 - Binary (nevus vs others)
# ---------------------------------------------------------------------------
BINARY_DIR         = DATASET_DIR / "binary"
BINARY_PREPROC_DIR = BINARY_DIR / "preprocessed"   # output of Project 1: vignette crop + hair removal + Shades of Gray (450x450 PNG)
BINARY_GT_CSV = {
    "train": BINARY_DIR / "train_ground_truth.csv",
    "val":   BINARY_DIR / "val_ground_truth.csv",
}
BINARY_CLASS_FOLDERS = {0: "nevus", 1: "others"}
BINARY_CLASS_NAMES   = ["nevus", "others"]
BINARY_RESULTS_DIR   = RESULTS_DIR / "binary"

# ---------------------------------------------------------------------------
# Challenge 2 - Multiclass (melanoma vs basal cell carcinoma vs squamous cell carcinoma)
# ---------------------------------------------------------------------------
MULTICLASS_DIR         = DATASET_DIR / "multiclass"
MULTICLASS_PREPROC_DIR = MULTICLASS_DIR / "preprocessed"   # only the test images are available in this variant
MULTICLASS_GT_CSV = {
    "train": MULTICLASS_DIR / "train_ground_truth.csv",
    "val":   MULTICLASS_DIR / "val_ground_truth.csv",
}
MULTICLASS_CLASS_FOLDERS = {0: "mel", 1: "bcc", 2: "scc"}
MULTICLASS_CLASS_NAMES   = ["mel", "bcc", "scc"]
MULTICLASS_RESULTS_DIR   = RESULTS_DIR / "multiclass"

# Everything that depends on the challenge. select_metric: validation metric that picks the best epoch.
TASKS = {
    "binary": dict(dir=BINARY_DIR, preproc_dir=BINARY_PREPROC_DIR, gt_csv=BINARY_GT_CSV,
                   class_folders=BINARY_CLASS_FOLDERS, class_names=BINARY_CLASS_NAMES,
                   results_dir=BINARY_RESULTS_DIR, select_metric="acc"),
    "multiclass": dict(dir=MULTICLASS_DIR, preproc_dir=MULTICLASS_PREPROC_DIR, gt_csv=MULTICLASS_GT_CSV,
                       class_folders=MULTICLASS_CLASS_FOLDERS, class_names=MULTICLASS_CLASS_NAMES,
                       results_dir=MULTICLASS_RESULTS_DIR, select_metric="kappa"),
}

# Side of the square images stored in the cache. Training crops / resizes from here to the model input (224).
CACHE_SIZE = 256

# ---------------------------------------------------------------------------
# Pretrained backbones (timm names, ImageNet weights)
# ---------------------------------------------------------------------------
TIMM_NAMES = {
    # Step 1-2 baselines
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "vit_s16":         "vit_small_patch16_224.augreg_in21k_ft_in1k",
    # Step 3 candidates (224 px pretrained weights for all, so no model starts with a resolution advantage)
    "resnet50":        "resnet50.a1_in1k",
    "densenet121":     "densenet121.ra_in1k",
    "efficientnet_b3": "efficientnet_b3.ra2_in1k",
    "convnext_t":      "convnext_tiny.fb_in22k_ft_in1k",
    "swin_t":          "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
    "swin_s": "swin_small_patch4_window7_224.ms_in22k_ft_in1k",
    "swin_b384": "swin_base_patch4_window12_384.ms_in22k_ft_in1k",  # native 384 px, 12x12 windows
    "dinov2_s14":      "vit_small_patch14_dinov2.lvd142m",       # self-supervised (LVD-142M), no ImageNet labels
}

# ---------------------------------------------------------------------------
# 8 diagnoses of the binary dataset (file-name prefixes), used to train the multiclass task with finer labels.
# mel/bcc/scc come first with the same indices as the multiclass task, so the first 3 outputs answer the multiclass task.
# ---------------------------------------------------------------------------
DIAG8_CLASS_NAMES = ["mel", "bcc", "scc", "nev", "bkl", "ack", "def", "vac"]
TASKS["diag8"] = dict(dir=BINARY_DIR, preproc_dir=BINARY_PREPROC_DIR, gt_csv=BINARY_GT_CSV,
                      class_folders=BINARY_CLASS_FOLDERS, class_names=DIAG8_CLASS_NAMES,
                      results_dir=MULTICLASS_RESULTS_DIR, select_metric="kappa")
