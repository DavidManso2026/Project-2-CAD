"""
Data pipeline — everything after the cache runs on the GPU.

1) `build_cache` : builds each split once as a single uint8 .npy array (N, size, size, 3) + labels.
                   Input variants (see src/preprocessing.py):
                     "pre"    : Project 1 preprocessed PNGs (vignette crop + hair removal + Shades of Gray)
                     "nohair" : same without hair removal, made here from the original JPGs
                     "raw"    : original JPGs, only resized / centre-cropped
2) `GpuLoader`   : keeps the split in RAM, copies one uint8 batch at a time to the GPU and builds it there:
                   random-resized-crop + flips + 90° rotations as ONE per-image affine warp (affine_grid /
                   grid_sample), then per-image colour jitter, then normalisation.

Why not a torch DataLoader with workers? On Windows every worker is a new process ("spawn") that has to re-import
torch + torchvision (~20 s each, slower in parallel), and torchvision's ColorJitter(hue) costs ~10 ms/image on CPU.
Doing it on the GPU removes both problems: no start-up time, no CPU bottleneck, and the GPU is always busy.
"""
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.config import CACHE_DIR, CACHE_SIZE, TASKS
from src.preprocessing import make_variant


# ---------------------------------------------------------------------------
# 1. Cache
# ---------------------------------------------------------------------------
def _imread_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)              # BGR uint8
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _load_variant(path, variant, size):
    """'pre': read the Project 1 PNG. Other variants: read the original JPG and preprocess it here."""
    img = _imread_rgb(path)
    if variant != "pre":
        img = make_variant(img, variant)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def file_list(split, variant="pre", task="binary"):
    """Return (paths, labels, filenames) of a split, in the order of its ground-truth CSV (test: sorted, label -1).
    'pre' points to the Project 1 PNGs, any other variant to the original JPGs."""
    t = TASKS[task]
    src_dir = t["preproc_dir"] if variant == "pre" else t["dir"]
    ext = ".png" if variant == "pre" else ".jpg"
    if split == "test":
        paths = sorted((src_dir / "test" / "testX").glob(f"*{ext}"))
        if not paths:
            raise FileNotFoundError(f"no {ext} images in {src_dir / 'test' / 'testX'}")
        return paths, np.full(len(paths), -1, dtype=np.int64), [p.stem + ".jpg" for p in paths]
    gt = pd.read_csv(t["gt_csv"][split])
    paths = [src_dir / split / t["class_folders"][l] / f.replace(".jpg", ext) for f, l in zip(gt.filename, gt.label)]
    return paths, gt.label.to_numpy(np.int64), gt.filename.tolist()


def binary_file_list(split, variant="pre"):
    return file_list(split, variant, "binary")


def cache_paths(split, size=CACHE_SIZE, task="binary", variant="pre"):
    stem = f"{task}_{split}_{size}" if variant == "pre" else f"{task}_{variant}_{split}_{size}"
    return CACHE_DIR / f"{stem}_images.npy", CACHE_DIR / f"{stem}_labels.npy", CACHE_DIR / f"{stem}_files.csv"


def build_cache(split, size=CACHE_SIZE, variant="pre", n_threads=16, overwrite=False, task="binary"):
    """Build the (N, size, size, 3) uint8 array of `split` for an input variant (skipped if it already exists)."""
    img_path, lbl_path, files_path = cache_paths(split, size, task, variant)
    if img_path.exists() and not overwrite:
        print(f"[cache] {variant}/{split}/{size}: already exists -> {img_path.name}")
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths, labels, files = file_list(split, variant, task)

    tmp_path = img_path.with_suffix(".tmp.npy")               # renamed at the end: no half-written cache if interrupted
    out = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(len(paths), size, size, 3))
    # OpenCV (and most of the numpy work) releases the GIL, so threads are enough to use all cores
    with ThreadPoolExecutor(n_threads) as ex:
        for i, img in enumerate(ex.map(lambda p: _load_variant(p, variant, size), paths)):
            out[i] = img
    out.flush()
    del out
    tmp_path.replace(img_path)
    np.save(lbl_path, labels)
    pd.DataFrame({"filename": files, "label": labels}).to_csv(files_path, index=False)
    print(f"[cache] {variant}/{split}/{size}: {len(paths)} images -> {img_path.name} "
          f"({img_path.stat().st_size / 1e9:.2f} GB)")


# "trainval" = train followed by val (final model, Aim D of the statement: merge both sets for the test submission)
MERGED_SPLITS = {"trainval": ("train", "val")}

# 5-fold cross-validation on train + val (Step 5, section 7): "trainval_cv5_f{k}_train" / "trainval_cv5_f{k}_val",
# k = 0..4. Stratified by label, fixed seed: the folds are the same in every run.
CV_PREFIX, CV_FOLDS, CV_SEED = "trainval_cv5_f", 5, 0


def trainval_labels(task="binary"):
    """Labels of train + val in cache order (the order of the ground-truth CSVs)."""
    return np.concatenate([pd.read_csv(TASKS[task]["gt_csv"][s]).label.to_numpy(np.int64) for s in MERGED_SPLITS["trainval"]])


def cv_fold_indices(k, n_folds=CV_FOLDS, seed=CV_SEED, task="binary"):
    """(train_idx, val_idx) of fold k, as sorted positions inside trainval."""
    from sklearn.model_selection import StratifiedKFold
    y = trainval_labels(task)
    return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))[k]


def _cv_indices(split, task="binary"):
    """Positions inside trainval of a cross-validation split name, None for any other split."""
    if not split.startswith(CV_PREFIX):
        return None
    k, part = split[len(CV_PREFIX):].split("_")
    tr, va = cv_fold_indices(int(k), task=task)
    return {"train": tr, "val": va}[part]


def load_labels(split, size=CACHE_SIZE, variant="pre", task="binary"):
    idx = _cv_indices(split, task)
    if idx is not None:
        return load_labels("trainval", size, variant, task)[idx]
    if split in MERGED_SPLITS:
        return np.concatenate([load_labels(s, size, variant, task) for s in MERGED_SPLITS[split]])
    return np.load(cache_paths(split, size, task, variant)[1])


def load_images(split, size=CACHE_SIZE, variant="pre", mmap=True, task="binary"):
    """(N, H, W, 3) uint8. Memory-mapped by default: only the images actually read are loaded."""
    idx = _cv_indices(split, task)
    if idx is not None:
        # rows of train and val picked from their memory-maps in chunks (no full-size temporary copy)
        parts = [load_images(s, size, variant, mmap=True, task=task) for s in MERGED_SPLITS["trainval"]]
        out = np.empty((len(idx), *parts[0].shape[1:]), dtype=np.uint8)
        pos, offset = 0, 0
        for x in parts:
            sel = idx[(idx >= offset) & (idx < offset + len(x))] - offset
            for c in range(0, len(sel), 1024):
                chunk = sel[c:c + 1024]
                out[pos:pos + len(chunk)] = x[chunk]
                pos += len(chunk)
            offset += len(x)
        return out
    if split in MERGED_SPLITS:
        # filled part by part from memory-maps: avoids np.concatenate's temporary second copy (11 GB at 448 px)
        parts = [load_images(s, size, variant, mmap=True, task=task) for s in MERGED_SPLITS[split]]
        out = np.empty((sum(len(x) for x in parts), *parts[0].shape[1:]), dtype=np.uint8)
        i = 0
        for x in parts:
            out[i:i + len(x)] = x
            i += len(x)
        return out
    return np.load(cache_paths(split, size, task, variant)[0], mmap_mode="r" if mmap else None)


# ---------------------------------------------------------------------------
# 2. GPU augmentation
# ---------------------------------------------------------------------------
DEFAULT_AUG = dict(
    scale=(0.6, 1.0),               # RandomResizedCrop: fraction of the image area kept
    ratio=(0.8, 1.25),              # RandomResizedCrop: aspect ratio range
    flip=True,                      # random horizontal + vertical flips
    rot90=True,                     # random k*90° rotation (lesions have no canonical orientation, no black corners)
    jitter=(0.2, 0.2, 0.2, 0.02),   # ColorJitter (brightness, contrast, saturation, hue); small hue: colour is diagnostic
)

# RGB <-> YIQ: a hue shift is a rotation of the (I, Q) chroma plane
_RGB2YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
_YIQ2RGB = torch.linalg.inv(_RGB2YIQ)


def _uniform(n, lo, hi, device):
    return lo + (hi - lo) * torch.rand(n, device=device)


def random_affine_theta(n, scale, ratio, flip, rot90, device):
    """
    Per-image 2x3 matrices for F.affine_grid (normalised coords in [-1, 1]) = RandomResizedCrop + flips + rot90:
        input_xy = centre + diag(w, h) @ R(k*90°) @ diag(fx, fy) @ output_xy
    """
    area = _uniform(n, *scale, device)
    log_r = _uniform(n, math.log(ratio[0]), math.log(ratio[1]), device)
    w = torch.sqrt(area * torch.exp(log_r)).clamp(max=1.0)          # crop width / image width
    h = torch.sqrt(area / torch.exp(log_r)).clamp(max=1.0)
    cx = _uniform(n, -1, 1, device) * (1 - w)                       # keep the crop inside the image
    cy = _uniform(n, -1, 1, device) * (1 - h)

    k = torch.randint(0, 4, (n,), device=device) if rot90 else torch.zeros(n, device=device, dtype=torch.long)
    ang = k.float() * (math.pi / 2)
    cos, sin = torch.cos(ang).round(), torch.sin(ang).round()
    fx = (torch.randint(0, 2, (n,), device=device) * 2 - 1).float() if flip else torch.ones(n, device=device)
    fy = (torch.randint(0, 2, (n,), device=device) * 2 - 1).float() if flip else torch.ones(n, device=device)

    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = w * cos * fx
    theta[:, 0, 1] = -w * sin * fy
    theta[:, 1, 0] = h * sin * fx
    theta[:, 1, 1] = h * cos * fy
    theta[:, 0, 2] = cx
    theta[:, 1, 2] = cy
    return theta


def color_jitter(x, jitter, rgb2yiq, yiq2rgb):
    """Per-image brightness / contrast / saturation / hue on a float batch in [0, 1] (same ranges as torchvision)."""
    b, c, s, hue = jitter
    n, dev = x.shape[0], x.device
    u = lambda a: (1 + _uniform(n, -a, a, dev)).view(n, 1, 1, 1)
    gray_w = rgb2yiq[0].view(1, 3, 1, 1)                            # luma weights
    if b:
        x = x * u(b)
    if c:
        m = (x * gray_w).sum(1, keepdim=True).mean((2, 3), keepdim=True)
        x = (x - m) * u(c) + m
    if s:
        g = (x * gray_w).sum(1, keepdim=True)
        x = (x - g) * u(s) + g
    if hue:
        t = _uniform(n, -hue, hue, dev) * 2 * math.pi
        rot = torch.zeros(n, 3, 3, device=dev)
        rot[:, 0, 0] = 1
        rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = t.cos(), -t.sin(), t.sin(), t.cos()
        x = torch.einsum("nij,njhw->nihw", yiq2rgb @ rot @ rgb2yiq, x)
    return x.clamp(0, 1)


class GpuLoader:
    """
    Iterable of (images, labels) batches built on the GPU.
      train=True : shuffled, drop_last, random affine (crop/flip/rot90) + colour jitter
      train=False: in order, full image resized to img_size (the lesion fills the vignette-cropped image)
    Output: float32 (B, 3, img_size, img_size) normalised with the backbone's mean / std, channels_last.
    storage="cpu" keeps the uint8 split in RAM and copies one batch at a time through pinned buffers (~12 MB, ~1 ms);
    "cuda" keeps it in GPU memory, but costs 3.7 GB of VRAM: if the total exceeds the 12 GB, Windows silently
    spills to system RAM and training becomes ~10x slower.
    oversample={class: k} (train only): every image of that class appears k times per epoch, each time with a
    different random augmentation. `labels` keeps the original (not repeated) labels.
    """
    def __init__(self, split, batch_size, train, img_size, mean, std, aug=None,
                 device="cuda", storage="cpu", channels_last=True, variant="pre", cache_size=CACHE_SIZE,
                 task="binary", oversample=None):
        self.aug = {**DEFAULT_AUG, **(aug or {})}
        self.batch_size, self.train, self.img_size = batch_size, train, img_size
        self.device, self.channels_last = torch.device(device), channels_last
        # one copy only, in (N, H, W, 3) layout (the permute to (3, H, W) is done per batch on the GPU).
        # The full array stays in ordinary RAM: batches go through two small pinned staging buffers (see _fetch).
        # Pinning the whole array is not needed and fails at 384 px (6.7 GB): PyTorch keeps pinned blocks of
        # previous runs cached and Windows limits the amount of page-locked memory.
        arr = load_images(split, cache_size, variant, mmap=False, task=task)
        self.images = torch.from_numpy(arr).to(storage) if storage == "cuda" else torch.from_numpy(arr)
        del arr
        self.labels = load_labels(split, cache_size, variant, task)
        self.epoch_idx = None                                   # image positions of one epoch; None = each image once
        if train and oversample:
            repeats = np.ones(len(self.labels), dtype=np.int64)
            for c, k in oversample.items():
                repeats[self.labels == int(c)] = int(k)
            self.epoch_idx = torch.from_numpy(np.repeat(np.arange(len(self.labels)), repeats))
        self._labels_dev = torch.from_numpy(self.labels).to(self.device)
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        self.rgb2yiq, self.yiq2rgb = _RGB2YIQ.to(self.device), _YIQ2RGB.to(self.device)
        # two pinned staging buffers: batch i+1 is gathered into one while batch i is still being copied from the
        # other, so the CPU never waits for the GPU (a copy from pageable memory would force a sync every step)
        if self.images.device.type == "cpu":
            shape = (batch_size, *self.images.shape[1:])
            self._buf = [torch.empty(shape, dtype=torch.uint8).pin_memory() for _ in range(2)]
            self._evt = [None, None]
            self._k = 0

    @property
    def n_epoch(self):
        """Images drawn per epoch (repeats included)."""
        return len(self.labels) if self.epoch_idx is None else len(self.epoch_idx)

    def __len__(self):
        n = self.n_epoch
        return n // self.batch_size if self.train else math.ceil(n / self.batch_size)

    def _fetch(self, idx_cpu):
        if self.images.device.type != "cpu":
            return self.images[idx_cpu.to(self.images.device)]
        k = self._k = 1 - self._k
        if self._evt[k] is not None:
            self._evt[k].synchronize()            # the copy that last used this buffer is finished
        buf = self._buf[k][:len(idx_cpu)]
        torch.index_select(self.images, 0, idx_cpu, out=buf)
        x = buf.to(self.device, non_blocking=True)
        self._evt[k] = torch.cuda.Event()
        self._evt[k].record()
        return x

    def _make_batch(self, idx, idx_dev=None):
        if idx_dev is None:
            idx_dev = idx.to(self.device)
        x = self._fetch(idx).permute(0, 3, 1, 2).float().div_(255)          # (B, 3, H, W) in [0, 1]
        if self.train:
            a = self.aug
            theta = random_affine_theta(len(idx), a["scale"], a["ratio"], a["flip"], a["rot90"], self.device)
            grid = F.affine_grid(theta, (len(idx), 3, self.img_size, self.img_size), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            if a["jitter"]:
                x = color_jitter(x, a["jitter"], self.rgb2yiq, self.yiq2rgb)
        elif x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", antialias=True,
                              align_corners=False)
        x = (x - self.mean) / self.std
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x, self._labels_dev[idx_dev]

    @torch.no_grad()
    def __iter__(self):
        n = self.n_epoch
        order = torch.randperm(n) if self.train else torch.arange(n)
        if self.epoch_idx is not None:
            order = self.epoch_idx[order]
        order_dev = order.to(self.device)                     # one transfer per epoch instead of one per batch
        for i in range(len(self)):
            s = slice(i * self.batch_size, (i + 1) * self.batch_size)
            yield self._make_batch(order[s], order_dev[s])

    def release(self):
        """Free the image copy and staging buffers (call when the run is over)."""
        self.images, self._buf = None, None
        torch.cuda.empty_cache()
