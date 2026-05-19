# Crop / Weed Semantic Segmentation (RGB Images)

This repository contains code, configuration, and templates for training and evaluating semantic segmentation models for crop/weed separation in RGB imagery.

## Repository contents

- `train.py` - training entry point using Hydra configuration
- `eval.py` - evaluation entry point for dataset-level IoU metrics
- `eval_per_image.py` - evaluation entry point for per-image IoU metrics
- `configs/` - Hydra config groups for models, datasets, and modes
- `models/` - model factory using `segmentation-models-pytorch`
- `utils/` - dataset loaders and metric utilities
- `notebooks/` - exploratory notebooks and visualization examples
- `outputs/` - generated experiment outputs and checkpoints
- `slurm_scripts/` - optional cluster job templates

## Requirements

Recommended environment:

- Python 3.11
- PyTorch with GPU support
- `hydra-core`
- `segmentation-models-pytorch`
- `torchmetrics`
- `python-dotenv`
- `neptune-client` (optional)
- `albumentations`
- `tqdm`
- `opencv-python`

### Example installation

Create and activate a virtual environment, then install the required packages:

```bash
conda create -n cwseg python=3.11
conda activate cwseg
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
pip install hydra-core neptune-client torchmetrics python-dotenv segmentation-models-pytorch albumentations tqdm opencv-python
```

If you do not use Neptune for experiment tracking, you can disable it by setting `mode.neptune.mode=debug` at runtime or in `configs/mode/train.yaml`.

## Usage

### Training

Run training with default settings:

```bash
python train.py
```

Override config options with Hydra-style command-line arguments:

```bash
python train.py model=upernet dataset=mixed_s20 mode.iterations=5000 mode.val_interval=130 mode.batch_size=8 model.encoder=tu-convnext_base 'mode.train_img_size=[384,384]' 'mode.eval_img_size=[1088,1696]'
```

### Evaluation

Evaluate a saved checkpoint:

```bash
python eval.py mode.checkpoint_path=/path/to/checkpoint.pt
```

### Per-image metrics

Compute per-image IoU metrics for a saved checkpoint:

```bash
python eval_per_image.py mode.checkpoint_path=/path/to/checkpoint.pt
```

## Configuration

The Hydra root config is `configs/config.yaml`. It selects default config groups for:

- `configs/model/` - model architecture and encoder settings
- `configs/dataset/` - dataset sources and RGB label mappings
- `configs/mode/` - training and evaluation settings

Example override:

```bash
python train.py dataset=real_steininger mode.batch_size=4
```

## Data layout

Datasets should be organized into image and mask directories. Paths are defined by dataset configs under `configs/dataset/`.

Example structure:

```text
/path/to/dataset/train/images/
/path/to/dataset/train/masks/
/path/to/dataset/val/images/
/path/to/dataset/val/masks/
/path/to/dataset/test/images/
/path/to/dataset/test/masks/
```

## Outputs

Training outputs and checkpoints are written under Hydra's runtime output directory, typically in `outputs/<timestamp>/...`.

## Optional cluster templates

The `slurm_scripts/` folder contains optional job submission templates for cluster environments. These are not required for local use and should be adapted to your own system.

## Notebooks

The notebooks in `notebooks/` are supplementary analysis artifacts. They may contain execution outputs and should be cleared before publishing if you want a minimal repository.

## Notes

- `configs/mode/eval.yaml` contains a checkpoint path placeholder; override it for your own tests.
- `train.py` uses Neptune if configured. Provide `NEPTUNE_API_TOKEN` or use debug mode for local experiments.
