import torch
from torchmetrics.classification import MulticlassJaccardIndex


def compute_iou(model, dataloader, num_classes, device):
    model.eval()
    model.to(device)
    metric = MulticlassJaccardIndex(num_classes=num_classes, average="none").to(device)

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            metric.update(preds, masks)

    per_class_iou = metric.compute()
    mean_iou = per_class_iou.mean().item()
    return mean_iou, per_class_iou.cpu().tolist()
