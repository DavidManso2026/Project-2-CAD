# Project 2 - CAD (deep learning): skin lesion classification

Fine-tuned ImageNet backbones (timm, PyTorch) for two challenges:

- **Binary:** nevus vs others.
- **Multiclass:** melanoma (mel) vs basal cell carcinoma (bcc) vs squamous cell carcinoma (scc), very imbalanced.

## Final results

5-fold cross-validation on train + val: every image is predicted by models that never saw it. The test set has no labels.

| Challenge | Final system | Images | Result |
|---|---|---|---|
| Binary | Swin-T + ConvNeXt-T + EfficientNet-B0 (448 px), average + TTA | 18,991 | **Accuracy 0.948** (recall nevus 0.952, others 0.943) |
| Multiclass | Swin-T + ViT-S/16 + EfficientNet-B0 (384 px), average + TTA, scc weight 1.5 | 6,352 | **Kappa 0.947** (recall mel 0.981, bcc 0.978, scc 0.862) |

TTA: average of 8 views of each image (4 rotations x flip). In the binary challenge the cross-validation trains for 40 epochs,
while the submitted models use the 20-epoch recipe (0.941 in the nested cross-validation on the validation set).

Tried afterwards in the multiclass challenge and not adopted: averaging 3 seeds (kappa 0.9474 vs 0.9471, +0.03 ± 0.12 points) and
backbones with weights fine-tuned at 384 px (at best +0.37 ± 0.68 points, 1 seed). The gain is smaller than its variation between folds.

Files to submit: `results/binary/final/binary_test_submission.csv` and `results/multiclass/final/multiclass_test_submission.csv`.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and run `uv sync` (creates `.venv` with PyTorch CUDA 12.8).
2. Put the challenge data in `dataset/` (not in the repo):
   ```
   dataset/binary/{train,val,test}/...       + train_ground_truth.csv, val_ground_truth.csv
   dataset/binary/preprocessed/...            (Project 1 preprocessed images, only for the "pre" variant)
   dataset/multiclass/{train,val,test}/...   + train_ground_truth.csv, val_ground_truth.csv
   ```
3. Run the notebooks of each challenge in order. The image caches (`dataset/cache`) are built automatically the first time.

## Notebooks

| Binary | Content |
|---|---|
| `binary_step1_base_recipe` | Base recipe |
| `binary_step2_freezing` | Fine-tuning strategy |
| `binary_step2b_input_ablation` | Preprocessing and resolution |
| `binary_step3_ranking` | Ranking of architectures |
| `binary_step4_tuning` | Hyperparameter tuning of the top 3 |
| `binary_step5_ensemble_tta` | Ensembles, TTA and cross-validation |
| `test_prediction` | Test prediction and submission file |

| Multiclass | Content |
|---|---|
| `1_class_imbalance` | Strategies against the class imbalance |
| `2_finetuning_initialization` | Fine-tuning strategy and initial weights |
| `3_ranking_tuning` | Ranking of architectures and tuning of the top 3 |
| `4_ensemble_cross_validation` | Ensembles, TTA, cross-validation and final training |
| `5_test_prediction` | Test prediction and submission file |
| `6_improvements` | Attempts to improve the final system: weights fine-tuned at 384 px and 3 seeds (not adopted) |

## Structure

- `src/` - data pipeline (GPU augmentation), preprocessing, models, training loop, prediction
- `notebooks/` - the experiments, already executed
- `results/{binary,multiclass}/` - metrics of every run (`summary.json`, `history.csv`, probabilities) and
  `RESULTADOS.txt` with all the results (in Spanish). Model weights (`best.pt`) are not included.
