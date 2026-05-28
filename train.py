"""
ViT-H/14 训练脚本（H100 优化版）
数据集  : CIFAR-10（32×32 → 336×336 双三次插值放大）
优化    : bf16 autocast、Flash Attention（见 model.py）、torch.compile
早停    : 测试集 accuracy 连续 5 个 epoch 无提升即终止
输出    : outputs/vit_h_best.pt  最优模型
          outputs/vit_h_final.pt 最终模型（含完整训练历史）
          outputs/training_curves.png  训练曲线（每 epoch 更新）
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torch.amp import autocast   # bf16 混合精度
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm            # 进度条

from model import ViTH

# ── 超参数 ─────────────────────────────────────────────────────────────────────
IMAGE_SIZE          = 336
BATCH_SIZE          = 256    # H100 80 GB 宽裕，拉大以充分利用带宽
EPOCHS              = 100
LR                  = 1e-3   # 更大 batch 对应更大 lr（linear scaling rule）
WEIGHT_DECAY        = 0.05
EARLY_STOP_PATIENCE = 5
LABEL_SMOOTHING     = 0.1
CLIP_GRAD           = 1.0
NUM_WORKERS         = 8      # H100 服务器 CPU 核多，多开 worker
OUTPUT_DIR          = "outputs"

# ── 设备 & 精度 ────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

IS_CUDA = DEVICE.type == "cuda"
IS_MPS  = DEVICE.type == "mps"

# bf16 仅在 CUDA（Ampere+）上启用；MPS/CPU 回退到 fp32
USE_BF16    = IS_CUDA and torch.cuda.is_bf16_supported()
AMP_DTYPE   = torch.bfloat16 if USE_BF16 else torch.float16
PIN_MEMORY  = IS_CUDA
# macOS spawn 不支持多进程 DataLoader，非 CUDA 时置 0
ACTUAL_WORKERS = NUM_WORKERS if IS_CUDA else 0


def build_loaders():
    """构建 CIFAR-10 数据加载器。"""
    MEAN    = (0.4914, 0.4822, 0.4465)
    STD     = (0.2023, 0.1994, 0.2010)
    BICUBIC = transforms.InterpolationMode.BICUBIC

    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_set = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=train_tf)
    test_set  = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=ACTUAL_WORKERS, pin_memory=PIN_MEMORY,
        drop_last=True, persistent_workers=(ACTUAL_WORKERS > 0)
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=ACTUAL_WORKERS, pin_memory=PIN_MEMORY,
        persistent_workers=(ACTUAL_WORKERS > 0)
    )
    return train_loader, test_loader, train_set, test_set


def evaluate(model, loader, criterion):
    """在给定数据集上评估，返回 (loss, accuracy)。"""
    model.eval()
    total_loss = correct = total = 0
    # 评估时也用 bf16，与训练一致、速度更快
    with torch.no_grad(), autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=IS_CUDA):
        pbar = tqdm(loader, desc="  评估", leave=False, unit="batch")
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct    += outputs.argmax(1).eq(labels).sum().item()
            total      += images.size(0)
            pbar.set_postfix(acc=f"{correct/total:.4f}")
    return total_loss / total, correct / total


def save_curves(train_losses, test_losses, train_accs, test_accs):
    """绘制并保存训练曲线（每个 epoch 更新一次）。"""
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, train_losses, "b-o", markersize=3, label="Train")
    ax1.plot(epochs, test_losses,  "r-o", markersize=3, label="Test")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve"); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in train_accs], "b-o", markersize=3, label="Train")
    ax2.plot(epochs, [a * 100 for a in test_accs],  "r-o", markersize=3, label="Test")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curve"); ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.suptitle("ViT-H / CIFAR-10 (336×336 bicubic)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── 入口保护（macOS spawn 多进程必须） ────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_loader, test_loader, train_set, test_set = build_loaders()

    # ── 模型 ──────────────────────────────────────────────────────────────────
    model = ViTH(num_classes=10).to(DEVICE)

    # torch.compile：图级融合优化，H100 上训练速度 +20~40%
    # 首个 batch 会有编译开销（约 1~2 min），之后每 batch 更快
    if IS_CUDA:
        print("torch.compile 编译中（首次运行需约 1~2 分钟）...")
        model = torch.compile(model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备        : {DEVICE}  |  bf16={USE_BF16}  |  compile={IS_CUDA}")
    print(f"参数量      : {n_params:,}")
    print(f"batch size  : {BATCH_SIZE}  |  num_workers: {ACTUAL_WORKERS}")
    print(f"训练样本    : {len(train_set)}  测试样本: {len(test_set)}")
    print("-" * 60)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # 余弦退火，从 LR 衰减到 1e-6
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_acc         = 0.0
    patience_counter = 0
    train_losses, test_losses = [], []
    train_accs,   test_accs   = [], []

    # ── epoch 循环 ─────────────────────────────────────────────────────────────
    epoch_bar = tqdm(range(1, EPOCHS + 1), desc="Epoch", unit="ep")
    for epoch in epoch_bar:
        model.train()
        epoch_loss = epoch_correct = epoch_total = 0
        t0 = time.time()

        # ── batch 循环（tqdm 进度条） ──────────────────────────────────────────
        batch_bar = tqdm(
            train_loader,
            desc=f"  Train [{epoch:3d}/{EPOCHS}]",
            leave=False,
            unit="batch",
        )
        for images, labels in batch_bar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()

            # bf16 混合精度前向（H100 Tensor Core 原生支持，速度翻倍）
            with autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=IS_CUDA):
                outputs = model(images)
                loss = criterion(outputs, labels)

            # bf16 不需要 GradScaler（动态范围足够），直接反向
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            optimizer.step()

            epoch_loss    += loss.item() * images.size(0)
            epoch_correct += outputs.argmax(1).eq(labels).sum().item()
            epoch_total   += images.size(0)

            # 实时更新进度条后缀
            batch_bar.set_postfix(
                loss=f"{epoch_loss/epoch_total:.4f}",
                acc=f"{epoch_correct/epoch_total:.4f}",
            )

        train_loss = epoch_loss / epoch_total
        train_acc  = epoch_correct / epoch_total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # 测试集评估（直接充当验证集）
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        scheduler.step()
        elapsed = time.time() - t0

        # epoch 摘要行
        summary = (
            f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"test loss={test_loss:.4f} acc={test_acc:.4f} | "
            f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
        )
        epoch_bar.write(f"Epoch [{epoch:3d}/{EPOCHS}]  {summary}")

        # 每个 epoch 更新曲线图
        save_curves(train_losses, test_losses, train_accs, test_accs)

        # ── 早停逻辑 ──────────────────────────────────────────────────────────
        if test_acc > best_acc:
            best_acc = test_acc
            patience_counter = 0
            torch.save({
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "test_acc":             test_acc,
                "train_acc":            train_acc,
            }, os.path.join(OUTPUT_DIR, "vit_h_best.pt"))
            epoch_bar.write(f"  >> 最优模型已保存  (test acc = {best_acc:.4f})")
        else:
            patience_counter += 1
            epoch_bar.write(f"  -- 无提升  ({patience_counter}/{EARLY_STOP_PATIENCE})")
            if patience_counter >= EARLY_STOP_PATIENCE:
                epoch_bar.write(f"\n早停触发，终止于 epoch {epoch}。最优测试精度: {best_acc:.4f}")
                break

    # ── 保存最终 checkpoint ────────────────────────────────────────────────────
    torch.save({
        "epoch":                epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "test_acc":             test_acc,
        "best_acc":             best_acc,
        "train_losses":         train_losses,
        "test_losses":          test_losses,
        "train_accs":           train_accs,
        "test_accs":            test_accs,
    }, os.path.join(OUTPUT_DIR, "vit_h_final.pt"))

    print(f"\n最终模型  →  {OUTPUT_DIR}/vit_h_final.pt")
    print(f"最优模型  →  {OUTPUT_DIR}/vit_h_best.pt")
    print(f"训练曲线  →  {OUTPUT_DIR}/training_curves.png")
    print(f"最优测试精度  :  {best_acc:.4f}")
