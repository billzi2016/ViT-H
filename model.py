"""
ViT-H/14 模型实现
- 图像大小: 336×336
- 图块大小: 14×14  →  576 个图块 (24×24)
- 嵌入维度: 1280
- Transformer 层数: 32
- 注意力头数: 16
- MLP 维度: 5120
"""

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """
    将输入图像划分为固定大小的图块并映射到嵌入空间。
    使用步长等于图块大小的卷积实现，等价于对每个图块做线性映射。
    """

    def __init__(self, image_size=336, patch_size=14, in_channels=3, embed_dim=1280):
        super().__init__()
        assert image_size % patch_size == 0, "图像大小必须能被图块大小整除"
        self.num_patches = (image_size // patch_size) ** 2  # 共 576 个图块
        # 卷积等价于对每个图块做线性投影
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)              # (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)，N=num_patches
        return x


class TransformerBlock(nn.Module):
    """
    标准 Pre-LN Transformer 块：
      x → LayerNorm → Multi-Head Self-Attention → 残差连接
        → LayerNorm → MLP (GELU) → 残差连接
    """

    def __init__(self, embed_dim=1280, num_heads=16, mlp_dim=5120, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        # batch_first=True：输入形状为 (B, N, D)，符合 ViT 约定
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),                 # ViT 使用 GELU 而非 ReLU
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # Pre-LN 注意力（先归一化再做注意力）
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)  # Q=K=V，自注意力
        x = x + attn_out                                  # 残差
        # Pre-LN MLP
        x = x + self.mlp(self.norm2(x))                  # 残差
        return x


class ViTH(nn.Module):
    """
    Vision Transformer Huge (ViT-H/14)。

    输入: (B, 3, 336, 336)  —— CIFAR-10 经双三次插值放大后的图像
    输出: (B, num_classes)  —— 分类 logits

    结构:
        1. Patch Embedding：图像 → 576 个图块向量
        2. 追加 [CLS] token，叠加可学习位置编码
        3. 32 层 Transformer Block
        4. 取 [CLS] token 输出 → LayerNorm → 全连接分类头
    """

    def __init__(
        self,
        image_size: int = 336,
        patch_size: int = 14,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 1280,
        depth: int = 32,
        num_heads: int = 16,
        mlp_dim: int = 5120,
        dropout: float = 0.1,
    ):
        super().__init__()

        # 图块嵌入层
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches  # 576

        # 分类 token，训练时被优化
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 可学习位置编码，长度 = num_patches + 1（含 CLS）
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # 32 层 Transformer
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_dim, dropout)
            for _ in range(depth)
        ])

        # 最终归一化层
        self.norm = nn.LayerNorm(embed_dim)
        # 分类头：仅使用 CLS token
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        """使用截断正态分布初始化，与原论文保持一致。"""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)

        # 1) 图块嵌入: (B, 576, 1280)
        x = self.patch_embed(x)

        # 2) 拼接 CLS token 并加位置编码
        cls = self.cls_token.expand(B, -1, -1)          # (B, 1, 1280)
        x = torch.cat([cls, x], dim=1)                  # (B, 577, 1280)
        x = self.pos_drop(x + self.pos_embed)

        # 3) 32 层 Transformer
        for block in self.blocks:
            x = block(x)

        # 4) 取 CLS token → 归一化 → 分类
        x = self.norm(x[:, 0])   # (B, 1280)
        return self.head(x)      # (B, num_classes)


if __name__ == "__main__":
    model = ViTH()
    total = sum(p.numel() for p in model.parameters())
    print(f"ViT-H 参数量: {total:,}")
    dummy = torch.randn(2, 3, 336, 336)
    out = model(dummy)
    print(f"输出形状: {out.shape}")  # 期望: (2, 10)
