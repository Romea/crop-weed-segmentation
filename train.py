import os
from tqdm import tqdm

import torch
import hydra
import neptune
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassJaccardIndex
from omegaconf import DictConfig
from dotenv import load_dotenv

from models.smp_factory import get_model
from utils.data import CropWeedSyntheticDataset, InfiniteRandomSampler
from utils.metrics import compute_iou


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    load_dotenv()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    run = neptune.init_run(
        project=cfg.mode.neptune.project,
        mode=cfg.mode.neptune.mode,
        source_files="**/*.py",
        api_token=os.environ.get("NEPTUNE_API_TOKEN"))

    # Load dataset
    train_dataset = CropWeedSyntheticDataset(
        cfg.dataset.train_dirs,
        cfg.dataset.rgb_mapping,
        is_train=True,
        max_sizes=cfg.mode.max_sizes,
        train_img_size=cfg.mode.train_img_size)
    val_dataset = CropWeedSyntheticDataset(
        cfg.dataset.val_dirs,
        cfg.dataset.rgb_mapping,
        is_train=False,
        eval_img_size=cfg.mode.eval_img_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.mode.batch_size,
        sampler=InfiniteRandomSampler(len(train_dataset)),
        num_workers=cfg.mode.num_workers)
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.mode.batch_size,
        num_workers=cfg.mode.num_workers,
        shuffle=False)

    # Model
    model = get_model(cfg).to(device)

    # Print total number of model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.mode.lr, weight_decay=cfg.mode.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.mode.iterations)
    class_weights = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    best_miou = -1
    iteration = 0
    iter_loss = 0.0
    # Metric to track training IoU
    train_metric = MulticlassJaccardIndex(
        num_classes=cfg.model.num_classes,
        average="none").to(device)

    loop = tqdm(train_loader, total=cfg.mode.iterations, desc="Training")
    for images, masks in loop:
        model.train()
        iteration += 1
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        scheduler.step()

        iter_loss += loss.item()

        # Update training IoU metric
        preds = torch.argmax(outputs, dim=1)
        train_metric.update(preds, masks)

        loop.set_postfix(iter=iteration, loss=loss.item())

        if iteration % cfg.mode.val_interval == 0:
            # Compute metrics on train and val sets
            train_per_class_iou = train_metric.compute().cpu().tolist()
            train_mean_iou = sum(train_per_class_iou) / len(train_per_class_iou)
            val_mean_iou, val_per_class_iou = compute_iou(
                model,
                val_loader,
                cfg.model.num_classes,
                device)

            # Logging to Neptune
            current_lr = optimizer.param_groups[0]['lr']
            run["train/lr"].append(current_lr)
            run["train/loss"].append(iter_loss / cfg.mode.val_interval)
            run["train/miou"].append(train_mean_iou)
            for i, iou in enumerate(train_per_class_iou):
                run[f"train/iou_per_class/class_{i}"].append(iou)
            run["val/miou"].append(val_mean_iou)
            for i, iou in enumerate(val_per_class_iou):
                run[f"val/iou_per_class/class_{i}"].append(iou)

            # Print to stdout
            print("=" * 60)
            print(f"Iteration {iteration}/{cfg.mode.iterations}")
            print(f"Loss: {iter_loss / cfg.mode.val_interval:.4f}")
            print(f"Train mIoU: {train_mean_iou:.4f}")
            print("Train per-class IoU:")
            for i, iou in enumerate(train_per_class_iou):
                print(f"  Class {i}: {iou:.4f}")

            print(f"Val mIoU: {val_mean_iou:.4f}")
            print("Val per-class IoU:")
            for i, iou in enumerate(val_per_class_iou):
                print(f"  Class {i}: {iou:.4f}")

            # Save best model
            if val_mean_iou > best_miou:
                best_miou = val_mean_iou
                ckpt_dir = os.path.join(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir, "checkpoints")
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir, f"best_model_{cfg.model.name}.pt")
                torch.save(model.state_dict(), ckpt_path)
                print(f"✅ New best model saved to {ckpt_path} (mIoU: {val_mean_iou:.4f})")

            iter_loss = 0.0
            train_metric.reset()

        if iteration >= cfg.mode.iterations:
            break

    # Save last model
    ckpt_dir = os.path.join(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"last_model_{cfg.model.name}.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"✅ Last model saved to {ckpt_path} (mIoU: {val_mean_iou:.4f})")

    run.stop()


if __name__ == "__main__":
    main()
