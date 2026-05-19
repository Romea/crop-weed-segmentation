#!/bin/bash

#SBATCH --job-name=cwseg_eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/cwseg_eval_%j.out
#SBATCH --error=logs/cwseg_eval_%j.err

# ----- SETUP ENVIRONMENT -----
# Adapt these lines to your own cluster environment.
# module load conda
# source /path/to/conda.sh
conda activate cwseg
cd /path/to/plant_segmentation_model

# ----- RUN THE EVALUATION SCRIPT -----

python eval_per_image.py