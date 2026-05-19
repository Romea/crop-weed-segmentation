import os
import csv

import torch
import hydra
from torch.utils.data import DataLoader
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig
from torchmetrics.classification import MulticlassJaccardIndex

from models.smp_factory import get_model
from utils.data import CropWeedSyntheticDataset


def compute_iou_per_image(model, dataloader, num_classes, device):
    model.eval()
    model.to(device)

    results = []
    with torch.no_grad():
        for images, masks, filenames in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            # Compute IoU for this sample
            metric = MulticlassJaccardIndex(num_classes=num_classes, average="none").to(device)
            metric.update(preds, masks)
            per_class_iou = metric.compute().cpu()

            # Identify which classes are actually present in the mask
            present_classes = torch.unique(masks)
            present_classes = present_classes[present_classes < num_classes]  # ignore any stray labels
            present_classes = present_classes.cpu()

            # Compute mean only over present classes
            if len(present_classes) > 0:
                valid_ious = per_class_iou[present_classes]
                mean_iou = valid_ious.mean().item()
            else:
                mean_iou = float("nan")  # no valid class

            results.append((filenames[0], mean_iou, per_class_iou.tolist()))

    return results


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
        batch_size=1,  # batch size 1 so filenames line up with outputs
        num_workers=cfg.mode.num_workers,
        shuffle=False)

    # Load model
    model = get_model(cfg).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    ckpt_path = cfg.mode.checkpoint_path
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Modified compute_miou: return per-image metrics
    # Expecting something like: [(filename, mean_iou, [class_ious...]), ...]
    per_image_metrics = compute_iou_per_image(
        model, test_loader, cfg.model.num_classes, device
    )

    # Save to CSV
    output_dir = HydraConfig.get().runtime.output_dir
    csv_path = os.path.join(output_dir, "eval_metrics_per_image.csv")

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        header = ["filename", "mean_iou"] + [f"class_{i}_iou" for i in range(cfg.model.num_classes)]
        writer.writerow(header)
        for filename, mean_iou, class_ious in per_image_metrics:
            row = [filename, f"{mean_iou:.4f}"] + [f"{iou:.4f}" for iou in class_ious]
            writer.writerow(row)

    print(f"📁 Per-image metrics saved to: {csv_path}")



if __name__ == "__main__":
    main()
