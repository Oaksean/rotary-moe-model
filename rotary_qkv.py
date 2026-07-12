"""
Rotary QKV Module
旋转QKV机制 - 核心创新模块
通过旋转权重矩阵实现参数共享和特征多样性
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from einops import rearrange


class RotaryWeight(nn.Module):
    """
    旋转权重矩阵模块
    通过旋转操作生成不同层的QKV权重
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        rotation_strategy: str = "layer_wise",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rotation_strategy = rotation_strategy

        # 基础权重矩阵 (共享)
        self.base_weight_q = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.base_weight_k = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.base_weight_v = nn.Parameter(torch.empty(hidden_size, hidden_size))

        # 旋转偏置 (可学习)
        self.rotation_bias = nn.Parameter(torch.zeros(4))  # 4个象限

        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        nn.init.xavier_uniform_(self.base_weight_q)
        nn.init.xavier_uniform_(self.base_weight_k)
        nn.init.xavier_uniform_(self.base_weight_v)

    def rotate_weight_90(self, weight: torch.Tensor, times: int = 1) -> torch.Tensor:
        """
        将权重矩阵旋转90度的倍数

        Args:
            weight: 权重矩阵 [out_features, in_features]
            times: 旋转次数 (1=90°, 2=180°, 3=270°)

        Returns:
            旋转后的权重矩阵
        """
        if times == 0:
            return weight
        elif times == 1:  # 90度
            return weight.t().flip(0)
        elif times == 2:  # 180度
            return weight.flip(0).flip(1)
        elif times == 3:  # 270度
            return weight.flip(0).t()
        else:
            return self.rotate_weight_90(weight, times % 4)

    def get_rotated_weight(
        self,
        base_weight: torch.Tensor,
        layer_idx: int,
        head_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """
        根据策略获取旋转后的权重

        Args:
            base_weight: 基础权重矩阵
            layer_idx: 层索引
            head_idx: 注意力头索引

        Returns:
            旋转后的权重
        """
        if self.rotation_strategy == "layer_wise":
            # 每层旋转不同角度
            rotation_times = layer_idx % 4
        elif self.rotation_strategy == "head_wise":
            # 每个头旋转不同角度
            rotation_times = head_idx % 4 if head_idx is not None else 0
        elif self.rotation_strategy == "mixed":
            # 混合策略: 层和头共同决定
            rotation_times = (layer_idx + (head_idx or 0)) % 4
        else:
            rotation_times = 0

        rotated = self.rotate_weight_90(base_weight, rotation_times)

        # 添加可学习的旋转偏置
        bias = self.rotation_bias[rotation_times]
        rotated = rotated + bias * torch.mean(rotated)

        return rotated

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        weight_type: str = "qkv",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入张量 [batch, seq_len, hidden_size]
            layer_idx: 层索引
            weight_type: 权重类型 ("qkv", "q", "k", "v")

        Returns:
            Q, K, V 张量
        """
        batch_size, seq_len, _ = x.shape

        # 获取旋转后的权重
        w_q = self.get_rotated_weight(self.base_weight_q, layer_idx)
        w_k = self.get_rotated_weight(self.base_weight_k, layer_idx)
        w_v = self.get_rotated_weight(self.base_weight_v, layer_idx)

        # 计算QKV
        q = F.linear(x, w_q)
        k = F.linear(x, w_k)
        v = F.linear(x, w_v)

        return q, k, v


class RotaryPositionalEmbedding(nn.Module):
    """
    旋转位置编码 (RoPE)
    与旋转QKV配合使用
    """

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 8192,
        base: int = 10000,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # 预计算频率
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # 预计算cos和sin
        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len: int):
        """预计算cos和sin缓存"""
        t = torch.arange(
            seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self, x: torch.Tensor, seq_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取位置编码

        Args:
            x: 输入张量
            seq_len: 序列长度

        Returns:
            cos, sin 张量
        """
        if seq_len > self.max_position_embeddings:
            self._set_cos_sin_cache(seq_len)

        return (
            self.cos_cached[:seq_len].to(x.dtype),
            self.sin_cached[:seq_len].to(x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """旋转张量的一半"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    应用旋转位置编码

    Args:
        q: Query张量 [batch, num_heads, seq_len, head_dim]
        k: Key张量 [batch, num_heads, seq_len, head_dim]
        cos: 余弦编码
        sin: 正弦编码

    Returns:
        应用位置编码后的Q和K
    """
    # 确保cos和sin的维度匹配
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
    sin = sin.unsqueeze(0).unsqueeze(0)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


class RotaryMultiHeadAttention(nn.Module):
    """
    旋转多头注意力模块
    结合旋转QKV和RoPE
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        max_position_embeddings: int = 8192,
        rotation_strategy: str = "layer_wise",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5

        # 旋转QKV权重
        self.rotary_weight = RotaryWeight(
            hidden_size, num_heads, head_dim, rotation_strategy
        )

        # 输出投影
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        # 旋转位置编码
        self.rotary_emb = RotaryPositionalEmbedding(head_dim, max_position_embeddings)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        前向传播

        Args:
            hidden_states: 输入张量 [batch, seq_len, hidden_size]
            layer_idx: 层索引
            attention_mask: 注意力掩码
            past_key_value: 过去的KV缓存
            use_cache: 是否使用缓存

        Returns:
            输出张量和可选的KV缓存
        """
        batch_size, seq_len, _ = hidden_states.shape

        # 计算旋转QKV
        q, k, v = self.rotary_weight(hidden_states, layer_idx)

        # 重塑为多头形式
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        # 应用旋转位置编码
        cos, sin = self.rotary_emb(q, seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # KV缓存
        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)

        if use_cache:
            present_key_value = (k, v)
        else:
            present_key_value = None

        # 计算注意力分数
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scaling

        # 应用注意力掩码
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # Softmax
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_weights = self.dropout(attn_weights)

        # 加权求和
        attn_output = torch.matmul(attn_weights, v)
        attn_output = rearrange(attn_output, "b h s d -> b s (h d)")

        # 输出投影
        attn_output = self.out_proj(attn_output)

        return attn_output, present_key_value


if __name__ == "__main__":
    # 测试旋转QKV
    batch_size = 2
    seq_len = 128
    hidden_size = 256
    num_heads = 8
    head_dim = 32

    model = RotaryMultiHeadAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        rotation_strategy="layer_wise",
    )

    x = torch.randn(batch_size, seq_len, hidden_size)

    # 测试不同层
    for layer_idx in range(4):
        output, _ = model(x, layer_idx=layer_idx)
        print(f"Layer {layer_idx} output shape: {output.shape}")

    # 参数统计
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # 对比标准注意力
    standard_attn_params = 4 * hidden_size * hidden_size  # Q, K, V, O
    rotary_attn_params = (
        3 * hidden_size * hidden_size + hidden_size * hidden_size
    )  # 共享QKV + O
    print(f"Standard attention params: {standard_attn_params:,}")
    print(f"Rotary attention params: {rotary_attn_params:,}")
    print(
        f"Parameter reduction: {(1 - rotary_attn_params / standard_attn_params) * 100:.1f}%"
    )
