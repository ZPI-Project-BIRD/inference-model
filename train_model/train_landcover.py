import argparse
import json
import math
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    SegformerConfig,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
    SegformerModel,
    get_cosine_schedule_with_warmup,
)

CLASSES = ["background", "forest", "water", "road"]
FOREGROUND = [1, 2, 3]
IGNORE = 255
PALETTE = np.array([[0, 0, 0], [34, 139, 34], [30, 110, 230], [230, 200, 40]], dtype=np.float32) / 255
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train SegFormer for forest / water / road segmentation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", type=Path, default=Path("crops/landcover_training"),
                        help="Folder with train.csv, val.csv, optional test.csv and class_stats.json.")
    parser.add_argument("--output", type=Path, default=Path("runs/landcover_b3"))
    parser.add_argument("--model", default="nvidia/mit-b3", help="Pretrained SegFormer encoder checkpoint.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--accumulation", type=int, default=4, help="Number of batches per optimizer update.")
    parser.add_argument("--class-weights", choices=["sqrt", "median", "none"], default="sqrt",
                        help="CE class weights from class_stats.json: sqrt of median-frequency weights, full median-frequency, or none.")
    parser.add_argument("--dice-weight", type=float, default=0.5, help="Loss = (1-w)*CE + w*Dice.")
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                        help="auto = bf16 if the GPU supports it, else fp16.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-every", type=int, default=1, help="Save validation previews every N epochs.")
    parser.add_argument("--preview-count", type=int, default=6)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint_latest.pt in the output folder.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation) < 1:
        parser.error("epochs, batch-size and accumulation must be positive.")
    if args.workers < 0 or args.preview_every < 1 or args.preview_count < 1:
        parser.error("workers must be non-negative; preview settings must be positive.")
    if not 0 < args.warmup_ratio < 1:
        parser.error("warmup-ratio must be between 0 and 1.")
    if not 0 <= args.dice_weight <= 1:
        parser.error("dice-weight must be between 0 and 1.")
    return args

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def worker_init(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % 2**32)
    
class LandcoverDataset(Dataset):
    def __init__(self, csv_path, processor, augment=False):
        self.rows = pd.read_csv(csv_path)
        self.processor = processor
        self.augment = augment
        self._handles = {}

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def _open(self, path):
        key = (os.getpid(), path)
        if key not in self._handles:
            self._handles[key] = rasterio.open(path)
        return self._handles[key]

    def close(self):
        pid = os.getpid()
        for (owner, _), handle in list(self._handles.items()):
            if owner == pid:
                handle.close()
        self._handles.clear()

    def _augment(self, image, mask):
        if random.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if random.random() < 0.5:
            image, mask = image[::-1], mask[::-1]
        turns = random.randint(0, 3)
        if turns:
            image, mask = np.rot90(image, turns), np.rot90(mask, turns)

        if random.random() < 0.7:
            pixels = image.astype(np.float32)
            pixels = pixels * random.uniform(0.85, 1.15) + random.uniform(-12, 12)
            gray = (0.299 * pixels[..., 0] + 0.587 * pixels[..., 1] + 0.114 * pixels[..., 2])[..., None]
            pixels = gray + random.uniform(0.90, 1.10) * (pixels - gray)
            image = np.clip(pixels, 0, 255).astype(np.uint8)
        if random.random() < 0.15:
            pixels = image.astype(np.float32) + np.random.normal(0, 2, image.shape)
            image = np.clip(pixels, 0, 255).astype(np.uint8)
        return image, mask

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        window = Window(int(row["x"]), int(row["y"]), int(row["crop_size"]), int(row["crop_size"]))
        image = np.moveaxis(self._open(row["image"]).read([1, 2, 3], window=window), 0, -1)
        image = np.clip(image, 0, 255).astype(np.uint8)
        mask = self._open(row["mask"]).read(1, window=window)
        if self.augment:
            image, mask = self._augment(image, mask)
        encoded = self.processor(images=np.ascontiguousarray(image), return_tensors="pt", do_resize=False)
        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "labels": torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64)),
        }

class CEDiceLoss(nn.Module):
    def __init__(self, weight=None, dice_weight=0.5):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        logits = F.interpolate(logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
        ce = F.cross_entropy(logits, target, weight=self.weight, ignore_index=IGNORE)
        if self.dice_weight == 0:
            return ce
        valid = (target != IGNORE).unsqueeze(1)
        probs = logits.softmax(dim=1) * valid
        onehot = F.one_hot(target.clamp(max=len(CLASSES) - 1), len(CLASSES)).permute(0, 3, 1, 2).float() * valid
        dims = (0, 2, 3)  # aggregate over the batch, so a class absent from one crop doesn't explode
        intersection = (probs * onehot).sum(dims)
        total = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * intersection + 1) / (total + 1)
        return (1 - self.dice_weight) * ce + self.dice_weight * (1 - dice.mean())

def load_class_weights(data_dir, mode):
    if mode == "none":
        return None
    path = data_dir / "class_stats.json"
    if not path.exists():
        print(f"WARNING: {path} not found; training without class weights")
        return None
    weights = json.loads(path.read_text(encoding="utf-8"))["train"]["median_frequency_weights"]
    w = np.array([weights[name] for name in CLASSES], dtype=np.float32)
    if mode == "sqrt":
        w = np.sqrt(w)
    w = w / w.mean()
    print("CE class weights: " + ", ".join(f"{n} {v:.2f}" for n, v in zip(CLASSES, w)))
    return torch.tensor(w)

def metrics_from_confusion(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    eps = 1e-7
    iou = tp / np.maximum(tp + fp + fn, eps)
    out = {"miou_fg": float(iou[FOREGROUND].mean()), "miou": float(iou.mean()),
           "pixel_acc": float(tp.sum() / max(cm.sum(), eps))}
    for i, name in enumerate(CLASSES):
        out[f"iou_{name}"] = float(iou[i])
        out[f"precision_{name}"] = float(tp[i] / max(tp[i] + fp[i], eps))
        out[f"recall_{name}"] = float(tp[i] / max(tp[i] + fn[i], eps))
    return out

def make_autocast(precision, device):
    if device.type != "cuda" or precision == "fp32":
        return lambda: torch.autocast("cuda", enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return lambda: torch.autocast("cuda", dtype=dtype)

@torch.no_grad()
def evaluate(model, loader, device, autocast):
    model.eval()
    k = len(CLASSES)
    cm = torch.zeros(k * k, dtype=torch.int64, device=device)
    for batch in tqdm(loader, desc="validate", leave=False):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        target = batch["labels"].to(device, non_blocking=True)
        with autocast():
            logits = model(pixel_values=pixels).logits
        logits = F.interpolate(logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
        prediction = logits.argmax(dim=1)
        valid = target != IGNORE
        cm += torch.bincount(target[valid] * k + prediction[valid], minlength=k * k)
    return metrics_from_confusion(cm.view(k, k).cpu().numpy())

def train_one_epoch(model, loader, optimizer, scheduler, scaler, loss_fn, device, accumulation, autocast):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, counted, skipped = 0.0, 0, 0
    progress = tqdm(loader, desc="train", leave=False)

    for step, batch in enumerate(progress, start=1):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        target = batch["labels"].to(device, non_blocking=True)
        with autocast():
            logits = model(pixel_values=pixels).logits
        loss = loss_fn(logits, target) / accumulation  # computed in fp32

        if not torch.isfinite(loss):
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            if skipped > 50:
                raise RuntimeError("More than 50 non-finite losses this epoch; lower --lr or use --precision fp32.")
            continue

        scaler.scale(loss).backward()
        if step % accumulation == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        batch_loss = loss.item() * accumulation
        total_loss += batch_loss
        counted += 1
        progress.set_postfix(loss=f"{batch_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
    if skipped:
        print(f"  WARNING: skipped {skipped} batches with non-finite loss")
    return total_loss / max(counted, 1)

def denormalize(tensor):
    image = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    return np.clip(image * STD + MEAN, 0, 1)

def colourize(mask):
    rgb = np.ones(mask.shape + (3,), dtype=np.float32)  # ignore -> white
    known = mask != IGNORE
    rgb[known] = PALETTE[mask[known]]
    return rgb

@torch.no_grad()
def save_previews(model, dataset, device, autocast, output_path, count=6):
    if not len(dataset):
        return
    model.eval()
    indices = np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int)
    fig, axes = plt.subplots(len(indices), 4, figsize=(14, 3.2 * len(indices)), squeeze=False)
    for row_idx, index in enumerate(indices):
        item = dataset[int(index)]
        with autocast():
            logits = model(pixel_values=item["pixel_values"].unsqueeze(0).to(device)).logits
        logits = F.interpolate(logits.float(), size=item["labels"].shape, mode="bilinear", align_corners=False)
        prediction = logits.argmax(dim=1)[0].cpu().numpy()
        target = item["labels"].numpy()
        image = denormalize(item["pixel_values"])
        wrong = (prediction != target) & (target != IGNORE)
        errors = image * 0.5
        errors[wrong] = [1, 0, 0]
        panels = [(image, "Aerial image"), (colourize(target), "Ground truth"),
                  (colourize(prediction), "Prediction"), (errors, f"Errors (red) {wrong.mean():.1%}")]
        for axis, (picture, title) in zip(axes[row_idx], panels):
            axis.imshow(picture)
            axis.set_title(title)
            axis.axis("off")
    fig.suptitle("black=background, green=forest, blue=water, yellow=road, white=ignore", y=1.0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

def save_dataset_examples(dataset, output_path, count=8):
    if not len(dataset):
        return
    indices = np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int)
    fig, axes = plt.subplots(len(indices), 2, figsize=(8, 3 * len(indices)), squeeze=False)
    for row_idx, index in enumerate(indices):
        item = dataset[int(index)]
        axes[row_idx, 0].imshow(denormalize(item["pixel_values"]))
        axes[row_idx, 0].set_title("Training crop")
        axes[row_idx, 1].imshow(colourize(item["labels"].numpy()))
        axes[row_idx, 1].set_title("Land-cover mask")
        for axis in axes[row_idx]:
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

def save_history(history, output_dir):
    if not history:
        return
    frame = pd.DataFrame(history)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    axes[0].plot(frame["epoch"], frame["train_loss"], label="Train loss")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    for name in CLASSES:
        axes[1].plot(frame["epoch"], frame[f"iou_{name}"], label=f"IoU {name}")
    axes[1].plot(frame["epoch"], frame["miou_fg"], "k--", label="mIoU forest/water/road")
    axes[1].set(title="Validation metrics", xlabel="Epoch", ylabel="IoU", ylim=(0, 1))
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_dashboard.png", dpi=150)
    plt.close(fig)

def save_json(data, path):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

def load_model(model_name, device):
    processor = SegformerImageProcessor.from_pretrained(model_name, do_resize=False)
    encoder = SegformerModel.from_pretrained(model_name)
    config = SegformerConfig.from_pretrained(
        model_name, num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)), label2id={n: i for i, n in enumerate(CLASSES)},
    )
    model = SegformerForSemanticSegmentation(config)
    model.segformer.load_state_dict(encoder.state_dict())
    del encoder
    model.to(device)
    model.gradient_checkpointing_enable()
    return model, processor

def make_loader(dataset, args, device, shuffle):
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=shuffle, drop_last=shuffle,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0, worker_init_fn=worker_init,
    )

def main():
    args = parse_args()
    seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = args.precision
    if precision == "auto":
        precision = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp16"
    if device.type != "cuda":
        precision = "fp32"
    autocast = make_autocast(precision, device)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
          + f" | precision: {precision}")

    train_csv, val_csv, test_csv = (args.data / f"{s}.csv" for s in ("train", "val", "test"))
    for path in (train_csv, val_csv):
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = pd.read_csv(train_csv, nrows=1)
    resolution = float(manifest["resolution_m"].iloc[0]) if "resolution_m" in manifest else None

    model, processor = load_model(args.model, device)
    train_ds = LandcoverDataset(train_csv, processor, augment=True)
    val_ds = LandcoverDataset(val_csv, processor)
    train_loader = make_loader(train_ds, args, device, shuffle=True)
    val_loader = make_loader(val_ds, args, device, shuffle=False)
    if not len(train_loader):
        raise RuntimeError("Training loader is empty. Reduce batch size or add more crops.")
    print(f"Training crops: {len(train_ds):,} | validation crops: {len(val_ds):,} | resolution: {resolution} m")
    save_dataset_examples(train_ds, args.output / "training_examples.png")
    train_ds.close()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.accumulation)
    total_steps = updates_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * args.warmup_ratio)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    loss_fn = CEDiceLoss(load_class_weights(args.data, args.class_weights), args.dice_weight).to(device)
    history, best_score, start_epoch = [], -1.0, 1
    latest_path = args.output / "checkpoint_latest.pt"
    history_path = args.output / "history.json"

    def save_best_model(target_dir, epoch, score):
        model.save_pretrained(target_dir)
        processor.save_pretrained(target_dir)
        save_json({"task": "landcover", "classes": CLASSES, "ignore_index": IGNORE,
                   "training_resolution_m": resolution, "crop_size": int(manifest["crop_size"].iloc[0]),
                   "epoch": epoch, "val_miou_fg": score, "base_model": args.model},
                  target_dir / "landcover_meta.json")

    if args.resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"No checkpoint to resume: {latest_path}")
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_score = checkpoint.get("best_miou_fg", -1.0)
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        print(f"Resuming at epoch {start_epoch}; best mIoU (fg) so far: {best_score:.4f}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, loss_fn,
                                     device, args.accumulation, autocast)
        metrics = evaluate(model, val_loader, device, autocast)
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics, "lr": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch}/{args.epochs} | loss {train_loss:.4f} | mIoU(fg) {metrics['miou_fg']:.4f} | "
              + " | ".join(f"{n} {metrics[f'iou_{n}']:.3f}" for n in CLASSES))
        save_json(history, history_path)
        save_history(history, args.output)

        improved = metrics["miou_fg"] > best_score
        if epoch == 1 or epoch % args.preview_every == 0 or improved:
            preview_dir = args.output / "previews"
            preview_dir.mkdir(exist_ok=True)
            save_previews(model, val_ds, device, autocast, preview_dir / f"epoch_{epoch:03d}.png", args.preview_count)

        if improved:
            best_score = metrics["miou_fg"]
            save_best_model(args.output / "best_model", epoch, best_score)
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "best_miou_fg": best_score, "metrics": metrics, "args": vars(args)},
                       args.output / "best.pt")
            print(f"  Saved new best model (mIoU fg {best_score:.4f})")

        torch.save({
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_miou_fg": best_score, "args": vars(args),
        }, latest_path)

    print(f"Training finished. Best validation mIoU (forest/water/road): {best_score:.4f}")
    print(f"Results saved to {args.output.resolve()}")

    if test_csv.exists() and (args.output / "best_model").exists():
        print("Evaluating best model on test set...")
        best_model = SegformerForSemanticSegmentation.from_pretrained(args.output / "best_model").to(device)
        test_loader = make_loader(LandcoverDataset(test_csv, processor), args, device, shuffle=False)
        test_metrics = evaluate(best_model, test_loader, device, autocast)
        print("Test: mIoU(fg) {:.4f} | ".format(test_metrics["miou_fg"])
              + " | ".join(f"{n} {test_metrics[f'iou_{n}']:.3f}" for n in CLASSES))
        save_json(test_metrics, args.output / "test_metrics.json")

if __name__ == "__main__":
    main()