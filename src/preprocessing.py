"""
Classical preprocessing, ported from Project 1 (src/preprocessing.py there) so this project is self-contained.

Pipeline used for the "pre" images (dataset/binary/preprocessed, made in Project 1):
  1. remove the round dermatoscope vignette (crop the largest square inside the circle)
  2. resize the shorter side to 450 and centre-crop 450x450
  3. hair removal (black-hat + thin/long component filter + Telea inpainting)
  4. Shades of Gray colour constancy (p = 6)

Input variants compared in Step 2b (`make_variant`):
  "pre"    : steps 1-4 (already on disk as PNG, built in Project 1)
  "nohair" : steps 1, 2, 4  (no hair removal: inpainting can leave artefacts a CNN/ViT may learn)
  "raw"    : step 2 only    (original image, just resized / centre-cropped)
"""
import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.segmentation import clear_border

PREPROCESSING_PARAMS = dict(      # values used in Project 1
    resizing_dim=450, kernel_size=17, threshold=10, min_length=40, max_width=10,
)


def get_valid_mask(img, threshold=40):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    dark = gray < threshold
    frame = dark.copy()
    frame[clear_border(dark)] = False          # dark pixels touching the border = vignette frame
    return ~frame


def has_vignette(valid):
    return not any([valid[0, 0], valid[0, -1], valid[-1, 0], valid[-1, -1]])


def crop_inside_halo(img, valid):
    ys, xs = np.where(valid)
    cy, cx = int(ys.mean()), int(xs.mean())
    radius = np.sqrt(valid.sum() / np.pi)
    half = int(radius / np.sqrt(2))            # half side of the square inscribed in the circle
    top, bottom = max(cy - half, 0), min(cy + half, img.shape[0])
    left, right = max(cx - half, 0), min(cx + half, img.shape[1])
    return img[top:bottom, left:right]


def resize_and_center_crop(img, size):
    h, w = img.shape[:2]
    scale = size / min(h, w)
    nw, nh = round(w * scale), round(h * scale)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top, left = (nh - size) // 2, (nw - size) // 2
    return img[top:top + size, left:left + size]


def remove_hair(img, kernel_size=17, threshold=10, min_length=40, max_width=10):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, cand = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand)
    lengths = np.bincount(labels[skeletonize(cand > 0)], minlength=n)
    widths = stats[:, cv2.CC_STAT_AREA] / np.maximum(lengths, 1)
    keep = (lengths >= min_length) & (widths <= max_width)
    keep[0] = False
    mask = np.where(keep[labels], 255, 0).astype(np.uint8)
    return cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def shades_of_gray(img, p=6):
    f = img.astype(np.float64)
    illum = np.power(np.mean(np.power(f, p), axis=(0, 1)), 1 / p)
    illum = illum / np.linalg.norm(illum)
    return np.clip(f / (illum * np.sqrt(3)), 0, 255).astype(np.uint8)


VARIANTS = ["pre", "nohair", "nohair_hr", "raw"]

# "nohair_hr": same as "nohair" but keeps more of the original pixels. Inside the halo, the 1024x1024 images have
# ~470-810 px of usable side (median ~630), which "nohair" shrinks to 450. 576 keeps most of that real detail.
HR_RESIZING_DIM = 576


def make_variant(img, variant, params=PREPROCESSING_PARAMS):
    """img: original RGB uint8 image. Returns the 450x450 RGB image of the requested variant."""
    if variant == "raw":
        return resize_and_center_crop(img, params["resizing_dim"])
    valid = get_valid_mask(img)
    if has_vignette(valid):
        img = crop_inside_halo(img, valid)
    size = HR_RESIZING_DIM if variant == "nohair_hr" else params["resizing_dim"]
    img = resize_and_center_crop(img, size)
    if variant == "pre":
        img = remove_hair(img, params["kernel_size"], params["threshold"], params["min_length"], params["max_width"])
    elif variant not in ("nohair", "nohair_hr"):
        raise ValueError(f"unknown variant {variant}, choose from {VARIANTS}")
    return shades_of_gray(img)
