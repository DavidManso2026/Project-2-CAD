"""
Training / evaluation loop shared by every experiment.

Base recipe (Step 1):
  * AdamW, no weight decay on biases / norms
  * linear warm-up + cosine decay, updated every step
  * cross-entropy with class weights (inverse frequency) and label smoothing
  * bf16 autocast + channels_last on the GPU, data augmentation on the GPU (src.data.GpuLoader)
  * model selection on the official validation set (best epoch by accuracy; kappa in the multiclass task),
    every epoch logged
"""
import json
import os
import math
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix, f1_score, cohen_kappa_score

from src.config import ROOT_DIR, TASKS
from src.data import GpuLoader
from src.models import create_model, model_data_config, param_groups, count_params, apply_freeze, set_train_mode


# share of GPU memory this process may use: 0.9 by default, VRAM_FRACTION=0.5 on the shared server
VRAM_FRACTION = float(os.environ.get("VRAM_FRACTION", 0.9))


def amp_dtype():
    """bf16 where the GPU supports it natively (Ampere and newer); fp16 + loss scaling on older GPUs
    (Turing / Volta: RTX 2070, TITAN V), which have no native bf16."""
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


@dataclass
class TrainConfig:
    model: str = "efficientnet_b0"          # key of TIMM_NAMES
    run_name: str = "run"
    task: str = "binary"                     # "binary" or "multiclass" (src.config.TASKS)
    step: str = "step1"                      # results go to results/<task>/<step>/<run_name>/
    experiment: str = ""                     # same as step, used instead of it when given
    init_from: str = ""                      # run folder (relative to the project) whose backbone weights are the starting
                                             # point instead of ImageNet; the head is always new
    freeze: str = "full"                     # freezing strategy, see src.models.FREEZE_STRATEGIES
    img_size: int = 224                      # network input resolution
    cache_size: int = 256                    # side of the cached images (crops / resizes go from here to img_size)
    variant: str = "pre"                     # input variant: pre / nohair / raw (src.preprocessing)
    epochs: int = 15
    batch_size: int = 64
    accum_steps: int = 1                     # gradient accumulation: the batch is split into accum_steps micro-batches
                                             # (same effective batch / optimizer steps, less GPU memory)
    lr: float = 3e-4                         # LR of the head (and backbone if backbone_lr_mult = 1)
    backbone_lr_mult: float = 1.0
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    min_lr_ratio: float = 0.01               # cosine ends at lr * min_lr_ratio
    label_smoothing: float = 0.1
    class_weights: bool = True
    oversample: dict = field(default_factory=dict)   # {class index: k}: images of that class seen k times per epoch
    drop_rate: float = 0.2
    drop_path_rate: float = 0.1
    aug: dict = field(default_factory=dict)  # overrides of src.data.DEFAULT_AUG
    storage: str = "cpu"                     # where the uint8 images live: "cpu" (pinned RAM) or "cuda" (only if VRAM is free)
    channels_last: bool = True
    compile: bool = False                    # torch.compile needs Triton (not official on Windows)
    optimizer: str = "adamw"                 # "adamw" or "sgd" (momentum 0.9, Nesterov)
    mixup_alpha: float = 0.0                 # Beta(alpha, alpha) for mixup; 0 = off
    cutmix_alpha: float = 0.0                # Beta(alpha, alpha) for cutmix; 0 = off
    mix_prob: float = 0.0                    # probability of mixing a batch (mixup or cutmix, 50/50 if both on)
    train_split: str = "train"               # "trainval" for the final model (train + val merged)
    val_split: str | None = "val"            # None: no validation (final model), the weights of stop_epoch are kept
    stop_epoch: int | None = None            # stop after this epoch (the LR schedule still spans `epochs`); None = epochs
    select_best: bool = True                 # False: the validation set is only monitored (curves); the weights and
                                             # predictions of the last epoch are kept (no epoch chosen on it)
    save_epoch_probs: bool = False           # also save the validation probabilities of every epoch
                                             # (val_probs_epochs.npy, float16, shape epochs x N x classes)
    seed: int = 42
    save_checkpoint: bool = True


def mix_batch(x, y, cfg, rng):
    """
    Mixup / CutMix on a GPU batch. Returns (x, y_a, y_b, lam): the loss is lam * CE(y_a) + (1 - lam) * CE(y_b).
    Mixup blends two images; CutMix pastes a random box of another image (lam = fraction of the original kept).
    """
    if cfg.mix_prob <= 0 or rng.random() > cfg.mix_prob or (cfg.mixup_alpha <= 0 and cfg.cutmix_alpha <= 0):
        return x, y, y, 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    use_cutmix = cfg.cutmix_alpha > 0 and (cfg.mixup_alpha <= 0 or rng.random() < 0.5)
    if use_cutmix:
        lam = rng.beta(cfg.cutmix_alpha, cfg.cutmix_alpha)
        H, W = x.shape[2:]
        rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = rng.integers(H), rng.integers(W)
        y1, y2 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x1, x2 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    else:
        lam = rng.beta(cfg.mixup_alpha, cfg.mixup_alpha)
        x = lam * x + (1 - lam) * x[perm]
    return x, y, y[perm], float(lam)


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def setup_cuda():
    """Fast GPU defaults: TF32 for the remaining fp32 matmuls."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False   # measured: 82 s of autotuning on EfficientNet for no speed gain
    # Windows silently spills VRAM over the physical 12 GB into system RAM (~10x slower). Capping PyTorch's allocator
    # turns that silent slowdown into an explicit out-of-memory error.
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)


def load_backbone(model, weights_path):
    """Copies every weight of a trained run except its head, which keeps the new random initialisation."""
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head_names = {n for n, p in model.named_parameters() if id(p) in head_ids}
    state = {k: v for k, v in torch.load(weights_path, map_location="cpu").items() if k not in head_names}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != head_names or unexpected:
        raise RuntimeError(f"{weights_path} does not match the model: missing {missing}, unexpected {unexpected}")


def warmup_cosine(total_steps, warmup_steps, min_ratio):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return f


def binary_metrics(y_true, prob_pos):
    """prob_pos = P(others). Positive class (1) = others."""
    y_pred = (prob_pos >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(
        acc=accuracy_score(y_true, y_pred),
        bal_acc=balanced_accuracy_score(y_true, y_pred),
        auc=roc_auc_score(y_true, prob_pos),
        f1=f1_score(y_true, y_pred),
        kappa=cohen_kappa_score(y_true, y_pred),
        sens=tp / (tp + fn),          # recall of "others"
        spec=tn / (tn + fp),          # recall of "nevus"
    )


def multiclass_metrics(y_true, probs, class_names):
    """probs: (N, C). Cohen's kappa (unweighted) is the selection metric; recall of every class is logged too."""
    y_pred = probs.argmax(1)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    recall = cm.diagonal() / cm.sum(1)
    probs = probs / probs.sum(1, keepdims=True)
    return dict(
        acc=accuracy_score(y_true, y_pred),
        bal_acc=recall.mean(),
        auc=roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels),
        f1=f1_score(y_true, y_pred, average="macro"),
        kappa=cohen_kappa_score(y_true, y_pred),
        **{f"recall_{c}": r for c, r in zip(class_names, recall)},
    )


def compute_metrics(task, y_true, probs):
    if task == "binary":
        return binary_metrics(y_true, probs[:, 1])
    if task == "diag8":
        # trained on 8 diagnoses, evaluated on mel/bcc/scc: keep their outputs (columns 0-2) and renormalise
        p3 = probs[:, :3].astype(np.float64)
        m = multiclass_metrics(y_true, p3 / p3.sum(1, keepdims=True), TASKS["multiclass"]["class_names"])
        return {**m, **{f"recall_{c}": float("nan") for c in TASKS["diag8"]["class_names"][3:]}}
    return multiclass_metrics(y_true, probs.astype(np.float64), TASKS[task]["class_names"])


@torch.no_grad()
def predict(model, loader):
    """Softmax probabilities (N, C) of a whole loader (bf16 autocast)."""
    model.eval()
    probs = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=amp_dtype()):
            logits = model(x)
        probs.append(logits.float().softmax(1).cpu())
    return torch.cat(probs).numpy()


def train(cfg: TrainConfig, verbose=True):
    setup_cuda()
    set_seed(cfg.seed)
    device = torch.device("cuda")
    task = TASKS[cfg.task]
    n_classes, metric = len(task["class_names"]), task["select_metric"]
    out_dir = Path(task["results_dir"]) / (cfg.experiment or cfg.step) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- model ----
    model = create_model(cfg.model, num_classes=n_classes, drop_rate=cfg.drop_rate, drop_path_rate=cfg.drop_path_rate,
                         img_size=cfg.img_size)
    if cfg.init_from:
        load_backbone(model, ROOT_DIR / cfg.init_from / "best.pt")
    norm = model_data_config(model)
    frozen_modules = apply_freeze(model, cfg.model, cfg.freeze)
    model.to(device)
    if cfg.channels_last:
        model.to(memory_format=torch.channels_last)

    # ---- data ----
    data_kw = dict(storage=cfg.storage, channels_last=cfg.channels_last, variant=cfg.variant, cache_size=cfg.cache_size,
                   task=cfg.task)
    train_dl = GpuLoader(cfg.train_split, cfg.batch_size, True, cfg.img_size, **norm, aug=cfg.aug,
                         oversample=cfg.oversample, **data_kw)
    # validation batch scaled down with accumulation: a big eval batch fragments the allocator cache and the next
    # training epoch can then run out of memory (seen with Swin-T at 384 px)
    val_dl = None
    if cfg.val_split:
        val_dl = GpuLoader(cfg.val_split, 128 // cfg.accum_steps, False, cfg.img_size, **norm, **data_kw)
        y_val = val_dl.labels
    last_epoch = cfg.stop_epoch or cfg.epochs

    # ---- loss: class weights = N / (C * N_c) ----
    weight = None
    if cfg.class_weights:
        counts = np.bincount(train_dl.labels, minlength=n_classes)
        weight = torch.tensor(len(train_dl.labels) / (n_classes * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)

    # ---- optimizer + schedule ----
    groups = param_groups(model, cfg.lr, cfg.weight_decay, cfg.backbone_lr_mult)
    if cfg.optimizer == "adamw":
        optimizer = torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.999), fused=True)
    elif cfg.optimizer == "sgd":
        optimizer = torch.optim.SGD(groups, lr=cfg.lr, momentum=0.9, nesterov=True)
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer}")
    mix_rng = np.random.default_rng(cfg.seed)
    dtype = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))  # does nothing with bf16
    steps_per_epoch = len(train_dl)
    total_steps = cfg.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(total_steps, int(cfg.warmup_epochs * steps_per_epoch), cfg.min_lr_ratio))

    step_fn = torch.compile(model) if cfg.compile else model
    total_p, trainable_p = count_params(model)
    if verbose:
        print(f"[{cfg.run_name}] {cfg.model} | freeze={cfg.freeze} | params {total_p/1e6:.1f}M (trainable {trainable_p/1e6:.1f}M) | "
              f"{steps_per_epoch} batches/epoch (batch {cfg.batch_size} = {cfg.accum_steps} x {cfg.batch_size // cfg.accum_steps}) | class weights {None if weight is None else weight.tolist()}")

    history, best_metric, best_probs, epoch_probs = [], -1.0, None, []
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    for epoch in range(1, last_epoch + 1):
        set_train_mode(model, frozen_modules)
        t0 = time.time()
        loss_sum, n_seen = torch.zeros((), device=device), 0
        n_correct = torch.zeros((), device=device)   # running train accuracy (augmented images, model in train mode)
        for x, y in train_dl:
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            x, ya, yb, lam = mix_batch(x, y, cfg, mix_rng)
            for xc, yac, ybc in zip(x.chunk(cfg.accum_steps), ya.chunk(cfg.accum_steps), yb.chunk(cfg.accum_steps)):
                with torch.autocast("cuda", dtype=dtype):
                    out = step_fn(xc)
                    loss_c = criterion(out, yac) if lam == 1.0 else lam * criterion(out, yac) + (1 - lam) * criterion(out, ybc)
                    loss_c = loss_c / cfg.accum_steps
                scaler.scale(loss_c).backward()
                loss = loss + loss_c.detach()
                # with mixup / cutmix the target is the label that dominates the mixed image
                n_correct += (out.detach().argmax(1) == (yac if lam >= 0.5 else ybc)).sum()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.detach() * x.size(0)     # stays on GPU: no sync every step
            n_seen += x.size(0)
        torch.cuda.synchronize()
        train_time = time.time() - t0

        if val_dl is None:                        # final model: no validation, keep the weights of the last epoch
            row = dict(epoch=epoch, train_loss=(loss_sum / n_seen).item(), train_acc=(n_correct / n_seen).item(),
                       lr=optimizer.param_groups[0]["lr"], train_time_s=train_time, img_per_s=n_seen / train_time)
            history.append(row)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)   # written every epoch (progress)
            if verbose:
                print(f"ep {epoch:2d} | train_loss {row['train_loss']:.4f} | train_acc {row['train_acc']:.4f} | "
                      f"{row['img_per_s']:.0f} img/s")
            continue
        probs = predict(model, val_dl)
        if cfg.save_epoch_probs:
            epoch_probs.append(probs.astype(np.float16))
        torch.cuda.empty_cache()                  # release the eval activations' cached blocks before training again
        val_loss = nn.functional.nll_loss(torch.log(torch.from_numpy(probs).clamp_min(1e-7)),
                                          torch.from_numpy(y_val)).item()
        m = compute_metrics(cfg.task, y_val, probs)
        row = dict(epoch=epoch, train_loss=(loss_sum / n_seen).item(), train_acc=(n_correct / n_seen).item(),
                   val_loss=val_loss, **m,
                   lr=optimizer.param_groups[0]["lr"], train_time_s=train_time, img_per_s=n_seen / train_time)
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)       # written every epoch (progress)

        improved = m[metric] > best_metric and cfg.select_best
        if improved:
            best_metric, best_probs = m[metric], probs
            if cfg.save_checkpoint:
                torch.save(model.state_dict(), out_dir / "best.pt")
        if verbose and cfg.task != "binary":
            recalls = " ".join(f"{c} {m[f'recall_{c}']:.3f}" for c in task["class_names"])
            print(f"ep {epoch:2d} | train_loss {row['train_loss']:.4f} | train_acc {row['train_acc']:.4f} | "
                  f"val_loss {val_loss:.4f} | kappa {m['kappa']:.4f} | acc {m['acc']:.4f} | recall {recalls} | "
                  f"{row['img_per_s']:.0f} img/s{' *' if improved else ''}")
        elif verbose:
            print(f"ep {epoch:2d} | train_loss {row['train_loss']:.4f} | train_acc {row['train_acc']:.4f} | "
                  f"val_loss {val_loss:.4f} | acc {m['acc']:.4f} "
                  f"| bal_acc {m['bal_acc']:.4f} | auc {m['auc']:.4f} | {row['img_per_s']:.0f} img/s"
                  f"{' *' if improved else ''}")

    hist = pd.DataFrame(history)
    hist.to_csv(out_dir / "history.csv", index=False)
    if val_dl is None:
        torch.save(model.state_dict(), out_dir / "best.pt")     # "best" = final weights (same file name for loading)
        summary = dict(run_name=cfg.run_name, model=cfg.model, final_model=True, train_split=cfg.train_split,
                       n_train=len(train_dl.labels), best_epoch=last_epoch, variant=cfg.variant, img_size=cfg.img_size,
                       img_per_s=hist.img_per_s.iloc[1:].mean() if len(hist) > 1 else hist.img_per_s.iloc[0],
                       total_time_min=(time.time() - t_start) / 60,
                       peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9, config=asdict(cfg))
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=float)
        if verbose:
            print(f"[{cfg.run_name}] final model, {len(train_dl.labels)} training images, stopped at epoch "
                  f"{last_epoch}/{cfg.epochs} | {summary['total_time_min']:.1f} min")
        train_dl.release()
        del model, optimizer
        torch.cuda.empty_cache()
        return summary, hist
    if not cfg.select_best:                   # monitoring only: "best" = last epoch
        best_probs = probs
        if cfg.save_checkpoint:
            torch.save(model.state_dict(), out_dir / "best.pt")
    np.save(out_dir / "val_probs_best.npy", best_probs)
    np.save(out_dir / "val_probs_last.npy", probs)
    if cfg.save_epoch_probs:
        np.save(out_dir / "val_probs_epochs.npy", np.stack(epoch_probs))
    best = hist.loc[hist[metric].idxmax()] if cfg.select_best else hist.iloc[-1]
    summary = dict(
        run_name=cfg.run_name, model=cfg.model, freeze=cfg.freeze, lr=cfg.lr, n_train=len(train_dl.labels),
        variant=cfg.variant, img_size=cfg.img_size, weight_decay=cfg.weight_decay, accum_steps=cfg.accum_steps,
        backbone_lr=cfg.lr * cfg.backbone_lr_mult,
        best_epoch=int(best.epoch), best_acc=best.acc, best_bal_acc=best.bal_acc, best_auc=best.auc,
        best_kappa=best.kappa,
        **(dict(best_sens=best.sens, best_spec=best.spec) if cfg.task == "binary" else
           {**{f"best_recall_{c}": best[f"recall_{c}"] for c in task["class_names"]}, "best_f1": best.f1,
            "last_kappa": hist.kappa.iloc[-1], "n_epoch_images": train_dl.n_epoch}),
        last_acc=hist.acc.iloc[-1], last_auc=hist.auc.iloc[-1],
        params_M=total_p / 1e6, trainable_M=trainable_p / 1e6,
        img_per_s=hist.img_per_s.iloc[1:].mean() if len(hist) > 1 else hist.img_per_s.iloc[0],
        total_time_min=(time.time() - t_start) / 60,
        peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9,
        config=asdict(cfg),
    )
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    if verbose:
        print(f"[{cfg.run_name}] best {metric} {best[metric]:.4f} @ epoch {int(best.epoch)} | "
              f"{summary['total_time_min']:.1f} min | peak GPU mem {summary['peak_mem_GB']:.1f} GB")
    train_dl.release(); val_dl.release()
    del model, optimizer
    torch.cuda.empty_cache()
    return summary, hist
