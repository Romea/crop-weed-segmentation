import os
import csv

import torch
import hydra
from torch.utils.data import DataLoader
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig

from models.smp_factory import get_model
from utils.data import CropWeedSyntheticDataset
from utils.metrics import compute_iou


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load validation dataset
    test_dataset = CropWeedSyntheticDataset(
        cfg.dataset.test_dirs,
        cfg.dataset.rgb_mapping,
        is_train=False,
        eval_img_size=cfg.mode.eval_img_size)

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.mode.batch_size,
        num_workers=cfg.mode.num_workers,
        shuffle=False)

    # Load model
    model = get_model(cfg).to(device)

    # Print total number of model parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    ckpt_path = cfg.mode.checkpoint_path
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Compute IoU metrics
    mean_iou, per_class_iou = compute_iou(
        model, test_loader, cfg.model.num_classes, device)

    print(f"Mean IoU: {mean_iou:.4f}")
    print("Per-class IoU:")
    for i, iou in enumerate(per_class_iou):
        print(f"  Class {i}: {iou:.4f}")

    # Save to CSV
    output_dir = HydraConfig.get().runtime.output_dir
    csv_path = os.path.join(output_dir, "eval_metrics.csv")

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "IoU"])
        for i, iou in enumerate(per_class_iou):
            writer.writerow([f"class_{i}", f"{iou:.4f}"])
        writer.writerow(["mean_iou", f"{mean_iou:.4f}"])

    print(f"📁 Metrics saved to: {csv_path}")


if __name__ == "__main__":
    main()
