import torch
import torch.nn as nn
from einops import rearrange

from .moduls import DiTBlock, FinalLayer, LabelEmbedder, PatchEmbed, TimestepEmbedder


class DiffusionTransformer(nn.Module):
    """完整的 Diffusion Transformer 模型."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        num_classes: int = 10,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.num_classes = num_classes

        # 补丁嵌入
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, hidden_size)
        self.num_patches = self.patch_embed.num_patches

        # 条件嵌入
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, dropout_prob=0.1)

        # Transformer块
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio, dropout) for _ in range(depth)])

        # 最终层
        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels)

        # 初始化权重
        self.initialize_weights()

    def initialize_weights(self) -> None:
        # 初始化补丁嵌入
        nn.init.trunc_normal_(self.patch_embed.proj.weight, std=0.02)

        # 初始化标签嵌入表
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # 初始化 AdaLN 和 FinalLayer 为零（AdaLN-Zero）
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """前向传播.

        Args:
            x: 输入张量 (B, C, H, W)
            t: 时间步 (B,)
            y: 类别标签 (B,).

        Returns:
            预测的噪声或图像 (B, C, H, W)
        """
        x = self.patch_embed(x)  # (B, num_patches, hidden_size)
        t_emb = self.t_embedder(t)  # (B, hidden_size)
        y_emb = self.y_embedder(y)  # (B, hidden_size)
        c = t_emb + y_emb  # (B, hidden_size)

        for block in self.blocks:
            x = block(x, c)

        x = self.final_layer(x, c)
        x = rearrange(
            x,
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=self.img_size // self.patch_size,
            w=self.img_size // self.patch_size,
            p1=self.patch_size,
            p2=self.patch_size,
        )
        return x

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """将补丁序列转换回图像."""
        return rearrange(
            x,
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=self.img_size // self.patch_size,
            w=self.img_size // self.patch_size,
            p1=self.patch_size,
            p2=self.patch_size,
        )
