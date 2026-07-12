"""
Linear Attention Module
线性注意力机制 - O(n)复杂度
支持长序列处理
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from einops import rearrange


class FeatureMap(nn.Module):
    """
    特征映射函数
    用于线性注意力的核函数
    """

    def __init__(self, feature_map_type: str = "relu", head_dim: int = 64):
        super().__init__()
        self.feature_map_type = feature_map_type
        self.head_dim = head_dim

        if feature_map_type == "elu":
            self.feature_map = F.elu
        elif feature_map_type == "relu":
            self.feature_map = F.relu
        elif feature_map_type == "softmax":
            self.feature_map = lambda x: F.softmax(x, dim=-1)
        elif feature_map_type == "exp":
            # 带偏移的指数映射，防止数值溢出
            self.feature_map = lambda x: torch.exp(x - x.max(dim=-1, keepdim=True)[0])
        else:
            raise ValueError(f"Unknown feature map: {feature_map_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用特征映射"""
        return self.feature_map(x) + 1e-6  # 防止除零


class LinearAttention(nn.Module):
    """
    线性注意力模块
    复杂度从O(n²)降到O(n)

    公式: Attention(Q, K, V) = φ(Q) @ (φ(K)^T @ V) / (φ(Q) @ φ(K)^T @ 1)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        feature_map: str = "relu",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5

        # QKV投影
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # 特征映射
        self.feature_map = FeatureMap(feature_map, head_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            attention_mask: 可选的注意力掩码

        Returns:
            输出张量 [batch, seq_len, hidden_size]
        """
        batch_size, seq_len, _ = hidden_states.shape

        # 计算QKV
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # 重塑为多头形式
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        # 应用特征映射
        q = self.feature_map(q) * self.scaling
        k = self.feature_map(k)

        # 线性注意力计算
        # φ(K)^T @ V: [batch, num_heads, head_dim, head_dim]
        kv = torch.einsum("bhnd,bhne->bhde", k, v)

        # φ(Q) @ (φ(K)^T @ V): [batch, num_heads, seq_len, head_dim]
        qkv = torch.einsum("bhnd,bhde->bhne", q, kv)

        # 归一化因子: φ(Q) @ φ(K)^T @ 1
        k_sum = k.sum(dim=2, keepdim=True)  # [batch, num_heads, 1, head_dim]
        normalizer = torch.einsum("bhnd,bhmd->bhnm", q, k_sum).squeeze(
            -1
        )  # [batch, num_heads, seq_len]
        normalizer = normalizer.unsqueeze(-1) + 1e-6  # 防止除零

        # 归一化
        attn_output = qkv / normalizer

        # 重塑回原始维度
        attn_output = rearrange(attn_output, "b h s d -> b s (h d)")

        # 输出投影
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout(attn_output)

        return attn_output


class CausalLinearAttention(nn.Module):
    """
    因果线性注意力
    支持自回归生成，使用递归计算
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        feature_map: str = "relu",
        kernel_size: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5

        # QKV投影
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # 特征映射
        self.feature_map = FeatureMap(feature_map, head_dim)

        # 短卷积增强局部信息
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size,
            padding=kernel_size - 1,
            groups=num_heads,
        )

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            past_state: 过去的状态 (KV累积)
            use_cache: 是否返回缓存状态

        Returns:
            输出张量和可选的状态缓存
        """
        batch_size, seq_len, _ = hidden_states.shape

        # 短卷积
        conv_out = self.conv(hidden_states.transpose(1, 2))[:, :, :seq_len].transpose(
            1, 2
        )
        hidden_states = hidden_states + conv_out

        # 计算QKV
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # 重塑为多头形式
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        # 应用特征映射
        q = self.feature_map(q) * self.scaling
        k = self.feature_map(k)

        # 递归计算
        if past_state is not None:
            kv_state, k_state = past_state
        else:
            kv_state = torch.zeros(
                batch_size,
                self.num_heads,
                self.head_dim,
                self.head_dim,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            k_state = torch.zeros(
                batch_size,
                self.num_heads,
                1,
                self.head_dim,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

        outputs = []
        for t in range(seq_len):
            # 更新状态
            k_t = k[:, :, t : t + 1, :]  # [batch, num_heads, 1, head_dim]
            v_t = v[:, :, t : t + 1, :]  # [batch, num_heads, 1, head_dim]

            kv_state = kv_state + torch.einsum("bhnd,bhne->bhde", k_t, v_t)
            k_state = k_state + k_t

            # 计算输出
            q_t = q[:, :, t : t + 1, :]  # [batch, num_heads, 1, head_dim]
            out_t = torch.einsum("bhnd,bhde->bhne", q_t, kv_state)
            normalizer = torch.einsum("bhnd,bhmd->bhnm", q_t, k_state) + 1e-6
            out_t = out_t / normalizer

            outputs.append(out_t)

        attn_output = torch.cat(outputs, dim=2)
        attn_output = rearrange(attn_output, "b h s d -> b s (h d)")

        # 输出投影
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout(attn_output)

        if use_cache:
            return attn_output, (kv_state, k_state)

        return attn_output, None


class HybridAttention(nn.Module):
    """
    混合注意力模块
    结合线性注意力和稀疏注意力
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        linear_ratio: float = 0.5,
        feature_map: str = "relu",
        sparse_block_size: int = 64,
        sparse_local_window: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.linear_ratio = linear_ratio

        # 线性注意力分支
        self.linear_attn = LinearAttention(
            hidden_size, num_heads, head_dim, feature_map, dropout
        )

        # 稀疏注意力分支
        self.sparse_attn = SparseAttention(
            hidden_size,
            num_heads,
            head_dim,
            sparse_block_size,
            sparse_local_window,
            dropout,
        )

        # 门控融合
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.SiLU(),
            nn.Linear(hidden_size // 4, 2),
            nn.Softmax(dim=-1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            attention_mask: 注意力掩码

        Returns:
            输出张量
        """
        # 计算两个分支
        linear_out = self.linear_attn(hidden_states, attention_mask)
        sparse_out = self.sparse_attn(hidden_states, attention_mask)

        # 动态门控融合
        gate_weights = self.gate(hidden_states)  # [batch, seq_len, 2]

        output = (
            gate_weights[:, :, 0:1] * linear_out + gate_weights[:, :, 1:2] * sparse_out
        )

        return output


class SparseAttention(nn.Module):
    """
    稀疏注意力模块
    只计算局部窗口和全局token的注意力
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        block_size: int = 64,
        local_window: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.local_window = local_window
        self.scaling = head_dim**-0.5

        # QKV投影
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            attention_mask: 注意力掩码

        Returns:
            输出张量
        """
        batch_size, seq_len, _ = hidden_states.shape

        # 计算QKV
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # 重塑为多头形式
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        # 创建稀疏注意力掩码
        sparse_mask = self._create_sparse_mask(seq_len, hidden_states.device)

        # 计算注意力分数
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scaling

        # 应用稀疏掩码
        attn_weights = attn_weights.masked_fill(sparse_mask == 0, float("-inf"))

        # 应用额外掩码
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

        return attn_output

    def _create_sparse_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        创建稀疏注意力掩码

        包含:
        1. 局部窗口 (每个token关注最近的local_window个token)
        2. 全局token (每个token关注第一个token)
        """
        mask = torch.zeros(seq_len, seq_len, device=device)

        # 局部窗口
        for i in range(seq_len):
            start = max(0, i - self.local_window)
            end = min(seq_len, i + self.local_window + 1)
            mask[i, start:end] = 1

        # 全局token (第一个token)
        mask[:, 0] = 1

        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]


if __name__ == "__main__":
    # 测试线性注意力
    batch_size = 2
    seq_len = 1024
    hidden_size = 256
    num_heads = 8
    head_dim = 32

    # 测试标准线性注意力
    linear_attn = LinearAttention(hidden_size, num_heads, head_dim)
    x = torch.randn(batch_size, seq_len, hidden_size)
    out = linear_attn(x)
    print(f"Linear attention output shape: {out.shape}")

    # 测试因果线性注意力
    causal_attn = CausalLinearAttention(hidden_size, num_heads, head_dim)
    out, state = causal_attn(x, use_cache=True)
    print(f"Causal linear attention output shape: {out.shape}")
    print(f"State shapes: kv={state[0].shape}, k={state[1].shape}")

    # 测试混合注意力
    hybrid_attn = HybridAttention(hidden_size, num_heads, head_dim)
    out = hybrid_attn(x)
    print(f"Hybrid attention output shape: {out.shape}")

    # 复杂度对比
    print("\n=== Complexity Comparison ===")
    print(f"Standard attention: O({seq_len}²) = {seq_len**2:,} operations")
    print(f"Linear attention: O({seq_len}) = {seq_len:,} operations")
    print(f"Speedup: {seq_len**2 / seq_len:.0f}x")
