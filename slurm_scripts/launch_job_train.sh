#!/bin/bash

#SBATCH --job-name=cwseg_train
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=5:00:00
#SBATCH --output=logs/cwseg_train_%j.out
#SBATCH --error=logs/cwseg_train_%j.err

# ----- SETUP ENVIRONMENT -----
# Adapt these lines to your own cluster environment.
# module load conda
# source /path/to/conda.sh
conda activate cwseg
cd /path/to/plant_segmentation_model

# ----- RUN THE TRAINING SCRIPT -----

python train.py \
    model=upernet \
    dataset=mixed_s20 \
    mode.iterations=5000 \
    mode.val_interval=130 \
    mode.batch_size=8 \
    model.encoder=tu-convnext_base \
    'mode.train_img_size=[384,384]' \
    'mode.eval_img_size=[1088,1696]'
