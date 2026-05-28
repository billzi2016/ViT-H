"""
ViT-H/14 训练脚本
数据集  : CIFAR-10（32×32 → 336×336 双三次插值放大）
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
import matplotlib
matplotlib.use("Agg")   # 非交互后端，适合服务器/无 GUI 环境
import matplotlib.pyplot as plt

from model import ViTH

# ── 超参数 ─────────────────────────────────────────────────────────────────────
IMAGE_SIZE           = 336    # 输入图像大小（双三次插值到此尺寸）
BATCH_SIZE           = 32     # 较大输入下的保守 batch size
EPOCHS               = 100    # 最大训练轮次（早停可提前终止）
LR                   = 3e-4   # AdamW 初始学习率
WEIGHT_DECAY         = 0.05   # 权重衰减，防止过拟合
EARLY_STOP_PATIENCE  = 5      # 测试 acc 连续不提升的最大容忍次数
LABEL_SMOOTHING      = 0.1    # 标签平滑，提升泛化
CLIP_GRAD            = 1.0    # 梯度裁剪上限
OUTPUT_DIR           = "outputs"

# ── 设备选择 ───────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")    # Apple Silicon
else:
    DEVICE = torch.device("cpu")

# macOS spawn 多进程 + MPS 不支持 pin_memory，需特殊处理
IS_MPS  = DEVICE.type == "mps"
IS_CUDA = DEVICE.type == "cuda"

# macOS 使用 spawn 启动子进程，num_workers>0 需 __main__ 保护；
# MPS 设备无 pin_memory 支持，CUDA 才开启
NUM_WORKERS = 4 if IS_CUDA else 0   # macOS/MPS 下置 0 避免 spawn 冲突
PIN_MEMORY  = IS_CUDA               # 仅 CUDA 支持 pin_memory


def build_loaders():
    """构建 CIFAR-10 数据加载器（首次运行自动下载数据集）。"""
    # CIFAR-10 官方 mean/std（在训练集上计算）
    MEAN    = (0.4914, 0.4822, 0.4465)
    STD     = (0.2023, 0.1994, 0.2010)
    BICUBIC = transforms.InterpolationMode.BICUBIC  # 双三次插值

    train_transform = transforms.Compose([
        # 将 32×32 图像双三次插值放大到 336×336
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=BICUBIC),
        transforms.RandomHorizontalFlip(),              # 随机水平翻转
        transforms.RandAugment(num_ops=2, magnitude=9), # 随机增强策略
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_set = torchvision.datasets.CIFAR10(
        "./data", train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        "./data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=True
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )
    return train_loader, test_loader, train_set, test_set


def evaluate(model, loader, criterion):
    """在给定数据集上计算平均 loss 和 accuracy。"""
    model.eval()
    total_loss = correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += outputs.argmax(1).eq(labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def save_curves(train_losses, test_losses, train_accs, test_accs):
    """绘制并保存 Loss 和 Accuracy 训练曲线（每个 epoch 更新一次）。"""
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss 曲线
    ax1.plot(epochs, train_losses, "b-o", markersize=3, label="Train")
    ax1.plot(epochs, test_losses,  "r-o", markersize=3, label="Test")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy 曲线（转为百分比）
    ax2.plot(epochs, [a * 100 for a in train_accs], "b-o", markersize=3, label="Train")
    ax2.plot(epochs, [a * 100 for a in test_accs],  "r-o", markersize=3, label="Test")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("ViT-H / CIFAR-10 (336×336 bicubic)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── 入口保护（macOS spawn 多进程必须放在此块内） ──────────────────────────────────
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_loader, test_loader, train_set, test_set = build_loaders()

    # ── 模型 ──────────────────────────────────────────────────────────────────
    model = ViTH(num_classes=10).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())

    print(f"设备       : {DEVICE}")
    print(f"参数量     : {n_params:,}")
    print(f"num_workers: {NUM_WORKERS}  pin_memory: {PIN_MEMORY}")
    print(f"训练样本   : {len(train_set)}  测试样本: {len(test_set)}")
    print(f"训练批次   : {len(train_loader)}  测试批次: {len(test_loader)}")
    print("-" * 60)

    # 损失函数：标签平滑 CrossEntropy
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # AdamW 优化器（ViT 标准配置）
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # 余弦退火学习率，从 LR 衰减到 1e-6
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # ── 训练主循环 ─────────────────────────────────────────────────────────────
    best_acc         = 0.0   # 历史最优测试精度
    patience_counter = 0     # 连续不提升的 epoch 计数（达到 5 时触发早停）
    train_losses, test_losses = [], []
    train_accs,   test_accs   = [], []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = epoch_correct = epoch_total = 0
        t0 = time.time()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            # 梯度裁剪，防止梯度爆炸
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            optimizer.step()

            epoch_loss    += loss.item() * images.size(0)
            epoch_correct += outputs.argmax(1).eq(labels).sum().item()
            epoch_total   += images.size(0)

            # 每 100 个 batch 打印一次进度
            if (batch_idx + 1) % 100 == 0:
                running_loss = epoch_loss / epoch_total
                running_acc  = epoch_correct / epoch_total
                print(f"  Epoch {epoch} [{batch_idx+1:4d}/{len(train_loader)}]"
                      f"  loss={running_loss:.4f}  acc={running_acc:.4f}")

        # 本 epoch 训练指标
        train_loss = epoch_loss / epoch_total
        train_acc  = epoch_correct / epoch_total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # 在测试集（直接充当验证集）上评估
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        # 更新学习率调度器
        scheduler.step()

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:3d}/{EPOCHS}]  "
              f"train loss={train_loss:.4f} acc={train_acc:.4f}  |  "
              f"test  loss={test_loss:.4f} acc={test_acc:.4f}  |  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  time={elapsed:.1f}s")

        # 每个 epoch 结束后更新训练曲线图
        save_curves(train_losses, test_losses, train_accs, test_accs)

        # ── 早停逻辑 ──────────────────────────────────────────────────────────
        if test_acc > best_acc:
            best_acc = test_acc
            patience_counter = 0
            # 保存最优权重（仅 model + optimizer 状态，体积较小）
            torch.save({
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "test_acc":             test_acc,
                "train_acc":            train_acc,
            }, os.path.join(OUTPUT_DIR, "vit_h_best.pt"))
            print(f"  >> 最优模型已保存  (test acc = {best_acc:.4f})")
        else:
            patience_counter += 1
            print(f"  -- 无提升  ({patience_counter}/{EARLY_STOP_PATIENCE})")
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n早停触发，终止于 epoch {epoch}。")
                print(f"最优测试精度: {best_acc:.4f}")
                break

    # ── 保存最终 checkpoint（含完整训练历史） ──────────────────────────────────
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

    print(f"\n最终模型已保存  →  {OUTPUT_DIR}/vit_h_final.pt")
    print(f"最优模型已保存  →  {OUTPUT_DIR}/vit_h_best.pt")
    print(f"训练曲线已保存  →  {OUTPUT_DIR}/training_curves.png")
    print(f"最优测试精度    :  {best_acc:.4f}")
