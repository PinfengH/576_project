import os
import sys
import time
import math
import random
import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.transforms as T
from torchvision.datasets import CIFAR100
from torch.utils.data import DataLoader
from torchvision.models import resnet18, resnet50

import timm
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# ============================================================
# Setup logging
# ============================================================

LOG_DIR = "./logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"train_log_{int(time.time())}.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)
logger.info("===== Training Script Started =====")

# ============================================================
# Global Config
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

@dataclass
class TrainConfig:
    batch_size: int = 128
    num_workers: int = 4
    epochs: int = 50
    base_lr: float = 0.1
    base_lr_vit: float = 3e-4
    weight_decay: float = 5e-4
    weight_decay_vit: float = 0.05
    momentum: float = 0.9
    log_interval: int = 100
    num_classes: int = 100
    save_dir: str = "./checkpoints"

cfg = TrainConfig()
os.makedirs(cfg.save_dir, exist_ok=True)

# ============================================================
# Dataset
# ============================================================

mean = (0.5071, 0.4865, 0.4409)
std = (0.2673, 0.2564, 0.2761)

from torchvision.transforms import RandAugment

train_transform_cnn = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean, std),
])

train_transform_cnn_strong = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    RandAugment(num_ops=2, magnitude=9),
    T.ToTensor(),
    T.Normalize(mean, std),
])

train_transform_vit = T.Compose([
    T.Resize(224),
    T.RandomResizedCrop(224, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean, std),
])

train_transform_vit_strong = T.Compose([
    T.Resize(224),
    T.RandomResizedCrop(224, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    RandAugment(num_ops=2, magnitude=9),
    T.ToTensor(),
    T.Normalize(mean, std),
])

test_transform_cnn = T.Compose([
    T.ToTensor(),
    T.Normalize(mean, std),
])

test_transform_vit = T.Compose([
    T.Resize(224),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean, std),
])


def get_cifar100_dataloaders(use_strong_aug=False, for_vit=False, batch_size=128, num_workers=4):

    if for_vit:
        train_transform = train_transform_vit_strong if use_strong_aug else train_transform_vit
        test_transform = test_transform_vit
    else:
        train_transform = train_transform_cnn_strong if use_strong_aug else train_transform_cnn
        test_transform = test_transform_cnn

    train_set = CIFAR100(root="./data", train=True, transform=train_transform, download=True)
    test_set = CIFAR100(root="./data", train=False, transform=test_transform, download=True)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader

# ============================================================
# Model Builders
# ============================================================

def create_cnn(model_name, num_classes=100):
    if model_name == "resnet18":
        model = resnet18(weights=None)
    elif model_name == "resnet50":
        model = resnet50(weights=None)
    else:
        raise ValueError(model_name)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def create_vit(model_name, pretrained=False, num_classes=100):
    if model_name == "vit_tiny":
        model_id = "vit_tiny_patch16_224"
    elif model_name == "vit_base":
        model_id = "vit_base_patch16_224"
    else:
        raise ValueError(model_name)

    return timm.create_model(model_id, pretrained=pretrained, num_classes=num_classes)

# ============================================================
# Accuracy helper
# ============================================================

def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()

    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []

    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0).item()
        res.append(correct_k * 100.0 / batch_size)

    return res

# ============================================================
# Training loop
# ============================================================

def train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch, cfg):

    model.train()
    running_loss = 0
    running_top1 = 0
    running_top5 = 0
    total = 0

    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
        scheduler.step()

        batch_size = x.size(0)
        total += batch_size
        top1, top5 = accuracy(out, y, topk=(1, 5))

        running_loss += loss.item() * batch_size
        running_top1 += top1 * batch_size
        running_top5 += top5 * batch_size

        if (batch_idx + 1) % cfg.log_interval == 0:
            logger.info(f"Epoch {epoch} Step [{batch_idx+1}/{len(train_loader)}] "
                        f"Loss {loss.item():.4f} Top1 {top1:.2f} Top5 {top5:.2f}")

    return (
        running_loss / total,
        running_top1 / total,
        running_top5 / total
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    running_loss = 0
    running_top1 = 0
    running_top5 = 0
    total = 0

    all_true = []
    all_pred = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = F.cross_entropy(out, y)

        batch_size = x.size(0)
        total += batch_size

        top1, top5 = accuracy(out, y, topk=(1, 5))
        running_loss += loss.item() * batch_size
        running_top1 += top1 * batch_size
        running_top5 += top5 * batch_size

        all_true.append(y.cpu().numpy())
        all_pred.append(out.argmax(1).cpu().numpy())

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)

    return (
        running_loss / total,
        running_top1 / total,
        running_top5 / total,
        all_true,
        all_pred
    )

# ============================================================
# Train wrapper
# ============================================================

def train_model(model_tag, model_type, pretrained, use_strong_aug, cfg):

    logger.info(f"\n===== Start Training: {model_tag}, pretrained={pretrained}, strong_aug={use_strong_aug} =====")

    if model_type == "cnn":
        train_loader, test_loader = get_cifar100_dataloaders(
            use_strong_aug=use_strong_aug, for_vit=False,
            batch_size=cfg.batch_size, num_workers=cfg.num_workers
        )
        model = create_cnn(model_tag)
        lr = cfg.base_lr
        wd = cfg.weight_decay

        optimizer = torch.optim.SGD(
            model.parameters(), lr=lr,
            momentum=cfg.momentum, weight_decay=wd, nesterov=True
        )
    else:
        train_loader, test_loader = get_cifar100_dataloaders(
            use_strong_aug=use_strong_aug, for_vit=True,
            batch_size=cfg.batch_size, num_workers=cfg.num_workers
        )
        model = create_vit(model_tag, pretrained=pretrained)
        lr = cfg.base_lr_vit
        wd = cfg.weight_decay_vit

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=wd
        )

    model = model.to(DEVICE)

    # cosine scheduling per-step
    total_steps = cfg.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps
    )

    history = {
        "train_loss": [], "train_top1": [], "train_top5": [],
        "test_loss": [], "test_top1": [], "test_top5": [],
    }

    best_top1 = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr_loss, tr1, tr5 = train_one_epoch(model, train_loader, optimizer, scheduler, DEVICE, epoch, cfg)
        te_loss, te1, te5, y_true, y_pred = evaluate(model, test_loader, DEVICE)
        dt = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["train_top1"].append(tr1)
        history["train_top5"].append(tr5)
        history["test_loss"].append(te_loss)
        history["test_top1"].append(te1)
        history["test_top5"].append(te5)

        logger.info(f"Epoch {epoch}/{cfg.epochs} - TrainTop1 {tr1:.2f} TestTop1 {te1:.2f} Time {dt:.1f}s")

        if te1 > best_top1:
            best_top1 = te1
            cm = confusion_matrix(y_true, y_pred)

            ckpt_path = os.path.join(
                cfg.save_dir,
                f"{model_tag}_pre{int(pretrained)}_aug{int(use_strong_aug)}.pth"
            )
            torch.save({
                "model_state": model.state_dict(),
                "history": history,
                "confusion_matrix": cm,
                "best_top1": best_top1,
            }, ckpt_path)

            logger.info(f"  >> New Best Top1={best_top1:.2f}, Saved to {ckpt_path}")

    return history

# ============================================================
# Train All Models
# ============================================================

if __name__ == "__main__":

    experiments = [
        ("resnet18", "cnn", False, False),
        ("resnet50", "cnn", False, False),
        ("vit_tiny", "vit", False, True),
        ("vit_tiny", "vit", True, True),
        ("vit_base", "vit", False, True),
        ("vit_base", "vit", True, True),
    ]

    for model_tag, model_type, pre, aug in experiments:
        train_model(model_tag, model_type, pre, aug, cfg)

    logger.info("===== All Experiments Completed =====")
