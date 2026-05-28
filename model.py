"""
ViT-H/14 模型实现
- 图像大小: 336×336
- 图块大小: 14×14  →  576 个图块 (24×24)
- 嵌入维度: 1280
- Transformer 层数: 32
- 注意力头数: 16
- MLP 维度: 5120
- 注意力: F.scaled_dot_product_attention（自动走 Flash Attention 内核）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """
    将输入图像划分为固定大小的图块并映射到嵌入空间。
    使用步长等于图块大小的卷积实现，等价于对每个图块做线性映射。
    """

    def __init__(self, image_size=336, patch_size=14, in_channels=3, embed_dim=1280):
        super().__init__()
        assert image_size % patch_size == 0, "图像大小必须能被图块大小整除"
        self.num_patches = (image_size // patch_size) ** 2  # 共 576 个图块
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                    # (B, D, H/P, W/P)
        return x.flatten(2).transpose(1, 2) # (B, N, D)


class TransformerBlock(nn.Module):
    """
    Pre-LN Transformer 块，注意力使用 F.scaled_dot_product_attention。
    PyTorch 2.0+ 会自动调度到 Flash Attention（CUDA）或 Memory-Efficient Attention，
    相比 nn.MultiheadAttention 显存从 O(N²) 降至 O(N)，速度更快。
    """

    def __init__(self, embed_dim=1280, num_heads=16, mlp_dim=5120, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.dropout   = dropout

        self.norm1 = nn.LayerNorm(embed_dim)
        # 合并 Q/K/V 投影为一个矩阵，减少内存碎片
        self.qkv  = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim)         # 输出投影

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        B, N, D = x.shape

        # ── Pre-LN 自注意力（先归一化再做注意力）────────────────────────────────
        normed = self.norm1(x)
        # 一次矩阵乘法同时算出 Q/K/V，避免三次单独乘法的显存碎片
        qkv = self.qkv(normed).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)   # (3, B, H, N, head_dim)
        q, k, v = qkv.unbind(0)             # 各自形状 (B, H, N, head_dim)

        # scaled_dot_product_attention：PyTorch 自动调度到 Flash Attention 内核
        # 显存从 O(N²) 降到 O(N)，H100 上比标准注意力快 ~2-4×
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, N, D)  # 还原 (B, N, D)
        x = x + self.proj(attn_out)                            # 残差连接

        # ── Pre-LN MLP ────────────────────────────────────────────────────────
        x = x + self.mlp(self.norm2(x))                        # 残差连接
        return x


class ViTH(nn.Module):
    """
    Vision Transformer Huge (ViT-H/14)。

    输入: (B, 3, 336, 336)  —— CIFAR-10 经双三次插值放大后的图像
    输出: (B, num_classes)  —— 分类 logits

    结构:
        1. Patch Embedding：图像 → 576 个图块向量
        2. 追加 [CLS] token，叠加可学习位置编码
        3. 32 层 Transformer Block（Flash Attention）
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

        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches  # 576

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 可学习位置编码，长度 = num_patches + 1（含 CLS）
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop  = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_dim, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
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

        # 1) 图块嵌入：图像切块 → 线性投影 (B, 576, 1280)
        x = self.patch_embed(x)

        # 2) 拼接 [CLS] token 并叠加可学习位置编码
        cls = self.cls_token.expand(B, -1, -1)           # (B, 1, 1280)
        x = torch.cat([cls, x], dim=1)                   # (B, 577, 1280)
        x = self.pos_drop(x + self.pos_embed)

        # 3) 32 层 Transformer Block（Flash Attention）
        for block in self.blocks:
            x = block(x)

        # 4) 取 [CLS] token → 归一化 → 分类头
        x = self.norm(x[:, 0])   # (B, 1280)
        return self.head(x)      # (B, num_classes)


if __name__ == "__main__":
    model = ViTH()
    total = sum(p.numel() for p in model.parameters())
    print(f"ViT-H 参数量: {total:,}")
    dummy = torch.randn(2, 3, 336, 336)
    out = model(dummy)
    print(f"输出形状: {out.shape}")  # 期望: (2, 10)
