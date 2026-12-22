"""Reproducible PyTorch Training Pipeline for AIML-FIS.

Features:
  - Auto GPU/CPU selection & AMP mixed precision on CUDA
  - Transfer learning with optional progressive backbone unfreezing
  - AdamW optimizer + Cosine Annealing LR with linear warmup
  - Gradient clipping & early stopping
  - Best & latest model checkpointing (weights + config + val threshold + metrics)
  - Optional TensorBoard / Weights & Biases logging (graceful if uninstalled)
  - Saves full training curves, validation evaluation JSON, and reproducibility seed
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ml.datasets.dataset import ForensicsDataset
from ml.losses.losses import LossWeights, MultiTaskForensicLoss
from ml.metrics.metrics import aggregate_metrics, compute_single_image_metrics, find_optimal_threshold
from ml.models.hybrid_model import create_model

logger = logging.getLogger("aiml_fis.train")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    arch: str = "aimlfis_hybrid"
    backbone: str = "resnet18"
    pretrained: bool = True
    img_size: int = 256
    batch_size: int = 8
    epochs: int = 6
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    freeze_backbone_epochs: int = 0
    grad_clip: float = 1.0
    early_stopping_patience: int = 5
    synthetic_aug_prob: float = 0.25
    seed: int = 42
    use_weighted_sampler: bool = True
    bce_weight: float = 1.0
    dice_weight: float = 1.0
    focal_weight: float = 0.5
    boundary_weight: float = 0.5
    tversky_weight: float = 0.2
    pos_weight: float = 2.0
    lambda_auth: float = 0.35
    lambda_type: float = 0.25
    manifest_csv: str = "data/processed/manifest.csv"
    data_root: str = "data/processed"
    output_dir: str = "experiments/runs/aimlfis_hybrid"
    checkpoint_dir: str = "checkpoints"
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    num_workers: int = 0


def _set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    bb = getattr(model, "backbone", None)
    if bb is not None:
        for p in bb.parameters():
            p.requires_grad = trainable


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    collect_probs: bool = False,
) -> Dict:
    model.eval()
    per_image: List[Dict] = []
    categories: List[str] = []
    img_probs: List[float] = []
    img_labels: List[int] = []
    stored_probs: List[np.ndarray] = []
    stored_gts: List[np.ndarray] = []
    val_loss_total = 0.0
    n_batches = 0

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        auth_lbls = batch["auth_label"]
        cats = batch["category"]

        outputs = model(imgs)
        logits = outputs["mask_logits"]
        probs = torch.sigmoid(logits).cpu().numpy()
        gts = masks.cpu().numpy()

        # Simple BCE tracking for curve parity
        bce = nn.functional.binary_cross_entropy_with_logits(logits, masks)
        val_loss_total += float(bce.item())
        n_batches += 1

        if "auth_logits" in outputs:
            ap = torch.softmax(outputs["auth_logits"], dim=1)[:, 1].cpu().numpy()
        else:
            # Derive image manipulation score from top-5% pixel probability mass
            flat = probs.reshape(probs.shape[0], -1)
            ap = np.percentile(flat, 95, axis=1)

        for i in range(imgs.size(0)):
            pm = probs[i, 0]
            gm = gts[i, 0]
            per_image.append(compute_single_image_metrics(pm, gm, threshold=threshold))
            categories.append(str(cats[i]))
            img_probs.append(float(ap[i]))
            img_labels.append(int(auth_lbls[i].item()))
            if collect_probs:
                stored_probs.append(pm)
                stored_gts.append(gm)

    summary = aggregate_metrics(per_image, categories=categories, img_probs=img_probs, img_labels=img_labels)
    summary["val_bce"] = round(val_loss_total / max(n_batches, 1), 4)
    summary["threshold"] = round(float(threshold), 3)
    if collect_probs:
        summary["_probs"] = stored_probs
        summary["_gts"] = stored_gts
    return summary


def train_model(cfg: TrainConfig) -> Dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    out_dir = Path(cfg.output_dir)
    ckpt_dir = Path(cfg.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save exact run config for reproducibility
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    df = pd.read_csv(cfg.manifest_csv)
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    cross_df = df[df["split"] == "cross_test"].copy().reset_index(drop=True)

    if cfg.max_train_samples and len(train_df) > cfg.max_train_samples:
        parts = []
        for _, g in train_df.groupby("label"):
            n_take = max(1, int(round(cfg.max_train_samples * len(g) / len(train_df))))
            parts.append(g.sample(min(len(g), n_take), random_state=cfg.seed))
        train_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    if cfg.max_val_samples and len(val_df) > cfg.max_val_samples:
        val_df = val_df.sample(cfg.max_val_samples, random_state=cfg.seed).reset_index(drop=True)

    train_ds = ForensicsDataset(
        train_df, cfg.data_root, img_size=cfg.img_size, augment=True, synthetic_aug_prob=cfg.synthetic_aug_prob
    )
    val_ds = ForensicsDataset(val_df, cfg.data_root, img_size=cfg.img_size, augment=False)
    test_ds = ForensicsDataset(test_df, cfg.data_root, img_size=cfg.img_size, augment=False) if not test_df.empty else None
    cross_ds = ForensicsDataset(cross_df, cfg.data_root, img_size=cfg.img_size, augment=False) if not cross_df.empty else None

    sampler = None
    if cfg.use_weighted_sampler and len(train_df) > 0:
        counts = train_df["label"].value_counts().to_dict()
        weights = [1.0 / max(1, counts.get(int(lbl), 1)) for lbl in train_df["label"].tolist()]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers) if test_ds else None
    cross_loader = DataLoader(cross_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers) if cross_ds else None

    model = create_model(cfg.arch, backbone_name=cfg.backbone, pretrained=cfg.pretrained, img_size=cfg.img_size)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    seg_weights = LossWeights(
        bce=cfg.bce_weight,
        dice=cfg.dice_weight,
        focal=cfg.focal_weight,
        boundary=cfg.boundary_weight,
        tversky=cfg.tversky_weight,
        pos_weight=cfg.pos_weight,
    )
    criterion = MultiTaskForensicLoss(
        seg_weights=seg_weights,
        lambda_auth=cfg.lambda_auth,
        lambda_type=cfg.lambda_type,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_lambda(epoch: int) -> float:
        if epoch < cfg.warmup_epochs:
            return float(epoch + 1) / float(max(1, cfg.warmup_epochs))
        progress = (epoch - cfg.warmup_epochs) / float(max(1, cfg.epochs - cfg.warmup_epochs))
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Optional TensorBoard writer
    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore
        tb_writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    except Exception:
        pass

    best_score = -1.0
    best_epoch = -1
    no_improve = 0
    history: List[Dict] = []

    best_ckpt_path = ckpt_dir / f"{cfg.arch}_best.pt"
    latest_ckpt_path = ckpt_dir / f"{cfg.arch}_latest.pt"

    t_start = time.time()
    print(f"[TRAIN] arch={cfg.arch} backbone={cfg.backbone} params={n_params/1e6:.2f}M device={device} "
          f"train={len(train_ds)} val={len(val_ds)} epochs={cfg.epochs}", flush=True)

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.time()
        if cfg.freeze_backbone_epochs > 0:
            _set_backbone_trainable(model, trainable=(epoch > cfg.freeze_backbone_epochs))

        model.train()
        loss_sums: Dict[str, float] = {}
        steps = 0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            auth_lbls = batch["auth_label"].to(device, non_blocking=True)
            type_lbls = batch["type_label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with contextlib.nullcontext() if not use_amp else torch.amp.autocast("cuda"):
                outputs = model(imgs)
                loss, parts = criterion(outputs, masks, auth_lbls, type_lbls)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            for k, v in parts.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + float(v)
            steps += 1

        scheduler.step()
        train_metrics = {k: round(v / max(steps, 1), 4) for k, v in loss_sums.items()}

        val_res = evaluate_loader(model, val_loader, device, threshold=0.5)
        # Selection score balances forged localization Dice + overall Dice (prevents trivial all-zero collapse!)
        forged_dice = float(val_res["forged_only"]["dice"] or 0.0)
        overall_dice = float(val_res["overall"]["dice"] or 0.0)
        sel_score = 0.65 * forged_dice + 0.35 * overall_dice

        ep_rec = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "elapsed_sec": round(time.time() - ep_t0, 2),
            "train_loss": train_metrics.get("total", train_metrics.get("seg_total", 0.0)),
            "train_bce": train_metrics.get("bce", 0.0),
            "train_dice_loss": train_metrics.get("dice", 0.0),
            "val_bce": val_res["val_bce"],
            "val_dice": overall_dice,
            "val_iou": float(val_res["overall"]["iou"] or 0.0),
            "val_forged_dice": forged_dice,
            "val_forged_iou": float(val_res["forged_only"]["iou"] or 0.0),
            "val_bf1": float(val_res["overall"]["boundary_f1"] or 0.0),
            "val_img_auroc": val_res["image_level"].get("auroc"),
            "selection_score": round(sel_score, 4),
        }
        history.append(ep_rec)

        if tb_writer is not None:
            tb_writer.add_scalar("loss/train", ep_rec["train_loss"], epoch)
            tb_writer.add_scalar("loss/val_bce", ep_rec["val_bce"], epoch)
            tb_writer.add_scalar("metrics/val_dice", ep_rec["val_dice"], epoch)
            tb_writer.add_scalar("metrics/val_forged_dice", ep_rec["val_forged_dice"], epoch)

        print(
            f"  ep {epoch:02d}/{cfg.epochs:02d} | loss={ep_rec['train_loss']:.4f} "
            f"| val_dice={overall_dice:.4f} | forged_dice={forged_dice:.4f} "
            f"| val_iou={ep_rec['val_iou']:.4f} | bf1={ep_rec['val_bf1']:.4f} "
            f"| {ep_rec['elapsed_sec']:.1f}s",
            flush=True,
        )

        # Save latest checkpoint
        ckpt_payload = {
            "arch": cfg.arch,
            "backbone": cfg.backbone,
            "img_size": cfg.img_size,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "selection_score": sel_score,
            "optimal_threshold": 0.5,
            "config": asdict(cfg),
        }
        torch.save(ckpt_payload, latest_ckpt_path)

        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            no_improve = 0
            torch.save(ckpt_payload, best_ckpt_path)
        else:
            no_improve += 1
            if no_improve >= cfg.early_stopping_patience:
                print(f"  [EARLY STOP] no improvement for {no_improve} epochs")
                break

    if tb_writer is not None:
        tb_writer.close()

    # Load best checkpoint for threshold optimization & final unbiased evaluation
    best_state = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state"])

    val_raw = evaluate_loader(model, val_loader, device, threshold=0.5, collect_probs=True)
    opt_thresh, thresh_curve = find_optimal_threshold(val_raw.pop("_probs"), val_raw.pop("_gts"))
    val_final = evaluate_loader(model, val_loader, device, threshold=opt_thresh)

    # Persist optimal threshold back into best checkpoint
    best_state["optimal_threshold"] = opt_thresh
    torch.save(best_state, best_ckpt_path)

    test_final = evaluate_loader(model, test_loader, device, threshold=opt_thresh) if test_loader else None
    cross_final = evaluate_loader(model, cross_loader, device, threshold=opt_thresh) if cross_loader else None

    result = {
        "arch": cfg.arch,
        "backbone": cfg.backbone,
        "params_m": round(n_params / 1e6, 3),
        "img_size": cfg.img_size,
        "device": str(device),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "optimal_threshold": opt_thresh,
        "threshold_curve": thresh_curve,
        "total_train_sec": round(time.time() - t_start, 2),
        "checkpoint_path": str(best_ckpt_path),
        "val_metrics": val_final,
        "test_metrics": test_final,
        "cross_dataset_metrics": cross_final,
        "history": history,
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(
        f"[DONE] {cfg.arch} | best_ep={best_epoch} thresh={opt_thresh:.2f} "
        f"| test_dice={(test_final['overall']['dice'] if test_final else 'N/A')} "
        f"| test_forged_dice={(test_final['forged_only']['dice'] if test_final else 'N/A')} "
        f"| cross_dice={(cross_final['overall']['dice'] if cross_final else 'N/A')}",
        flush=True,
    )
    return result


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train AIML-FIS forensic localization model")
    p.add_argument("--arch", default="aimlfis_hybrid")
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--manifest", default="data/processed/manifest.csv")
    p.add_argument("--data-root", default="data/processed")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, default=None)
    args = p.parse_args()
    return TrainConfig(
        arch=args.arch,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        manifest_csv=args.manifest,
        data_root=args.data_root,
        output_dir=args.output_dir or f"experiments/runs/{args.arch}",
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = parse_args()
    train_model(cfg)
