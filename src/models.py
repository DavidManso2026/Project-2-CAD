"""
Model creation (timm, ImageNet weights) and optimizer parameter groups.
The freezing strategies of Step 2 will be added here.
"""
import timm
import torch.nn as nn

from src.config import TIMM_NAMES


_NO_DROP_PATH = {"densenet121"}     # timm DenseNet has no stochastic depth


def create_model(name, num_classes=2, drop_rate=0.2, drop_path_rate=0.1, pretrained=True, img_size=None):
    """
    name: key of TIMM_NAMES ("efficientnet_b0", "vit_s16", "resnet50", ...).
    timm replaces the ImageNet classifier with a new, randomly initialised Linear(num_classes) head.
    drop_rate      : dropout before the head.
    drop_path_rate : stochastic depth inside the backbone (regulariser used by both architectures).
    """
    kwargs = dict(drop_rate=drop_rate)
    if name not in _NO_DROP_PATH:
        kwargs["drop_path_rate"] = drop_path_rate
    if img_size is not None and name.startswith(("vit", "dinov2", "swin")):
        # Transformers have a fixed token grid: timm interpolates the pretrained position embeddings
        # (ViT 14x14 -> 24x24 at 384, DINOv2 37x37 -> 27x27 at 378) to the new size.
        kwargs["img_size"] = img_size
        if name.startswith("swin") and img_size != 224:
            # Swin-T at 224 uses 7x7 windows on 56/28/14/7 grids. At 384 the grids are 96/48/24/12, so the standard
            # 384 configuration uses 12x12 windows; timm interpolates the relative-position bias tables.
            kwargs["window_size"] = img_size // 32
    model = timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=num_classes, **kwargs)
    # Small init of the new head. timm's EfficientNet init uses U(+-1/sqrt(fan_out)) = +-0.7 for 2 classes, which gives
    # logits of +-15 (loss ~3) at step 0 and sends large random gradients into the pretrained backbone.
    head = model.get_classifier()
    nn.init.trunc_normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    return model


def model_data_config(model):
    """Input normalisation the backbone was pretrained with (ImageNet mean/std for EfficientNet, 0.5/0.5 for ViT augreg)."""
    cfg = timm.data.resolve_model_data_config(model)
    return dict(mean=cfg["mean"], std=cfg["std"])


# ---------------------------------------------------------------------------
# Freezing strategies (Step 2)
# ---------------------------------------------------------------------------
# Prefixes of the parameter names that stay TRAINABLE. Partial unfreezing is defined by depth (fraction of the
# backbone's blocks, counted from the output), so it means the same for both architectures:
#   EfficientNet-B0: 16 MBConv blocks in 7 stages (1,2,2,3,3,4,1) -> blocks[5:] = last 5/16, blocks[4:] = last 8/16
#   ViT-S/16      : 12 transformer blocks                       -> blocks.8+  = last 4/12, blocks.6+  = last 6/12
_HEADS = {"efficientnet_b0": ["classifier"], "vit_s16": ["head"]}
_TOPS = {"efficientnet_b0": ["conv_head", "bn2"], "vit_s16": ["norm", "fc_norm"]}   # layers between blocks and head
_PARTIAL = {
    "efficientnet_b0": {"partial_33": ["blocks.5", "blocks.6"],
                        "partial_50": ["blocks.4", "blocks.5", "blocks.6"]},
    "vit_s16":         {"partial_33": [f"blocks.{i}." for i in range(8, 12)],
                        "partial_50": [f"blocks.{i}." for i in range(6, 12)]},
}
for _d in (_HEADS, _TOPS, _PARTIAL):
    _d["vit_s16_384"] = _d["vit_s16"]          # same architecture, weights fine-tuned at 384 px
FREEZE_STRATEGIES = ["frozen", "partial_33", "partial_50", "full", "full_difflr"]


def apply_freeze(model, name, strategy):
    """
    Sets requires_grad according to the strategy and returns the list of fully-frozen modules.
      frozen      : only the new head is trained (linear probing)
      partial_33  : last ~1/3 of the backbone blocks + top layers + head
      partial_50  : last half of the backbone blocks + top layers + head
      full        : everything trainable
      full_difflr : everything trainable; the lower backbone LR is set through backbone_lr_mult in TrainConfig
    Frozen modules must be kept in eval() mode during training (see set_train_mode): otherwise BatchNorm would keep
    updating its running statistics and dropout / stochastic depth would still perturb the frozen features.
    """
    if strategy in ("full", "full_difflr"):
        trainable = None
    elif strategy == "frozen":
        trainable = _HEADS[name]
    elif strategy in ("partial_33", "partial_50"):
        trainable = _HEADS[name] + _TOPS[name] + _PARTIAL[name][strategy]
    else:
        raise ValueError(f"unknown strategy {strategy}, choose from {FREEZE_STRATEGIES}")

    for pname, p in model.named_parameters():
        p.requires_grad = trainable is None or any(pname.startswith(t) for t in trainable)

    frozen_modules = []
    for mname, m in model.named_modules():
        params = list(m.parameters())
        if mname and params and not any(p.requires_grad for p in params):
            frozen_modules.append(m)
    return frozen_modules


def set_train_mode(model, frozen_modules):
    """model.train() for the trainable part, eval() for frozen modules (fixed BN statistics, no dropout/drop-path)."""
    model.train()
    for m in frozen_modules:
        m.eval()


def head_parameters(model):
    return list(model.get_classifier().parameters())


def param_groups(model, lr, weight_decay, backbone_lr_mult=1.0):
    """
    AdamW parameter groups:
      * no weight decay on biases and normalisation weights (1-D tensors) and on ViT pos-embed / cls-token,
      * the backbone can use a lower LR than the new head (backbone_lr_mult < 1), used in Step 2.
    Frozen parameters (requires_grad=False) are skipped.
    """
    head_ids = {id(p) for p in head_parameters(model)}
    no_wd_names = getattr(model, "no_weight_decay", lambda: set())()
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head_ids
        no_wd = p.ndim <= 1 or n in no_wd_names
        key = (is_head, no_wd)
        if key not in groups:
            groups[key] = dict(params=[], lr=lr * (1.0 if is_head else backbone_lr_mult),
                               weight_decay=0.0 if no_wd else weight_decay,
                               name=f"{'head' if is_head else 'backbone'}{'_nowd' if no_wd else ''}")
        groups[key]["params"].append(p)
    return list(groups.values())


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
