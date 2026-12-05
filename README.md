# Project 2 - CAD (deep learning): skin lesion classification

Binary challenge (nevus vs others) with fine-tuned ImageNet backbones (timm, PyTorch).

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and run `uv sync` (creates `.venv` with PyTorch CUDA 12.8).
2. Put the challenge data in `dataset/` (not in the repo):
   ```
   dataset/binary/{train,val,testX}/...   + train_ground_truth.csv, val_ground_truth.csv
   dataset/binary/preprocessed/...         (Project 1 preprocessed images, only for the "pre" variant)
   ```
3. Run the notebooks in order (`notebooks/binary_step*.ipynb`). The image caches (`dataset/cache`) are built
   automatically the first time.

## Structure

- `src/` – data pipeline (GPU augmentation), preprocessing, models, training loop
- `notebooks/` – one notebook per step of the plan (base recipe, freezing, input ablation, ranking, tuning)
- `results/binary/` – metrics of every run (`summary.json`, `history.csv`, validation probabilities) and
  `RESULTADOS.txt` with all results. Model weights (`best.pt`) are not included.
