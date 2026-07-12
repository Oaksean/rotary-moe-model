"""
Shared Weight MoE Module
共享权重多路由MoE - 核心创新模块
多个专家共享核心权重，仅保留路由特定的投影层
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
from einops import rearrange


class SharedWeightExpert(nn.Module):
    """
    共享权重专家模块
    所有专家共享核心权重，通过路由特定投影实现差异化
    """

    def __init__(
        self,
        hidden_size: int,
        shared_intermediate_size: int,
        expert_intermediate_size: int,
        num_experts: int,
        hidden_act: str = "silu",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.shared_intermediate_size = shared_intermediate_size
        self.expert_intermediate_size = expert_intermediate_size
        self.num_experts = num_experts

        # 共享核心权重 (所有专家共享)
        self.shared_up_proj = nn.Linear(
            hidden_size, shared_intermediate_size, bias=False
        )
        self.shared_down_proj = nn.Linear(
            shared_intermediate_size, hidden_size, bias=False
        )
        self.shared_gate_proj = nn.Linear(
            hidden_size, shared_intermediate_size, bias=False
        )

        # 路由特定投影 (每个专家独立)
        # 上投影路由
        self.route_up_projs = nn.ModuleList(
            [
                nn.Linear(
                    shared_intermediate_size, expert_intermediate_size, bias=False
                )
                for _ in range(num_experts)
            ]
        )

        # 下投影路由
        self.route_down_projs = nn.ModuleList(
            [
                nn.Linear(
                    expert_intermediate_size, shared_intermediate_size, bias=False
                )
                for _ in range(num_experts)
            ]
        )

        # 门控路由
        self.route_gate_projs = nn.ModuleList(
            [
                nn.Linear(
                    shared_intermediate_size, expert_intermediate_size, bias=False
                )
                for _ in range(num_experts)
            ]
        )

        # 激活函数
        if hidden_act == "silu":
            self.act_fn = F.silu
        elif hidden_act == "gelu":
            self.act_fn = F.gelu
        elif hidden_act == "relu":
            self.act_fn = F.relu
        else:
            raise ValueError(f"Unknown activation: {hidden_act}")

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_idx: int,
    ) -> torch.Tensor:
        """
        单个专家的前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            expert_idx: 专家索引

        Returns:
            专家输出
        """
        # 共享核心计算
        shared_up = self.shared_up_proj(hidden_states)
        shared_gate = self.shared_gate_proj(hidden_states)
        shared_hidden = shared_up * self.act_fn(shared_gate)

        # 路由特定计算
        route_up = self.route_up_projs[expert_idx](shared_hidden)
        route_gate = self.route_gate_projs[expert_idx](shared_hidden)
        route_hidden = route_up * self.act_fn(route_gate)

        # 下投影
        route_down = self.route_down_projs[expert_idx](route_hidden)

        # 共享下投影
        output = self.shared_down_proj(route_down)
        output = self.dropout(output)

        return output


class MultiRouteRouter(nn.Module):
    """
    多路由路由器
    支持多种路由策略和负载均衡
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int = 2,
        router_hidden_size: int = 256,
        noise_std: float = 0.1,
        load_balance_weight: float = 0.01,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        self.load_balance_weight = load_balance_weight

        # 路由网络
        self.router = nn.Sequential(
            nn.Linear(hidden_size, router_hidden_size),
            nn.SiLU(),
            nn.Linear(router_hidden_size, num_experts),
        )

        # 专家重要性分数 (可学习)
        self.expert_importance = nn.Parameter(torch.ones(num_experts))

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        路由前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]

        Returns:
            router_probs: 路由概率 [batch, seq_len, num_experts]
            expert_indices: 选中的专家索引 [batch, seq_len, top_k]
            expert_weights: 专家权重 [batch, seq_len, top_k]
        """
        batch_size, seq_len, _ = hidden_states.shape

        # 计算路由logits
        router_logits = self.router(hidden_states)  # [batch, seq_len, num_experts]

        # 添加噪声 (训练时)
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(router_logits) * self.noise_std
            router_logits = router_logits + noise

        # 应用专家重要性
        router_logits = router_logits * self.expert_importance

        # Softmax得到路由概率
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-K选择
        expert_weights, expert_indices = torch.topk(router_probs, self.top_k, dim=-1)

        # 归一化权重
        expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True)

        return router_probs, expert_indices, expert_weights

    def compute_load_balance_loss(
        self,
        router_probs: torch.Tensor,
        expert_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算负载均衡损失

        Args:
            router_probs: 路由概率 [batch, seq_len, num_experts]
            expert_indices: 选中的专家索引 [batch, seq_len, top_k]

        Returns:
            负载均衡损失
        """
        batch_size, seq_len, _ = router_probs.shape

        # 计算每个专家的平均路由概率
        mean_router_probs = router_probs.mean(dim=[0, 1])  # [num_experts]

        # 计算每个专家被选中的频率
        expert_mask = F.one_hot(
            expert_indices, self.num_experts
        ).float()  # [batch, seq_len, top_k, num_experts]
        expert_mask = expert_mask.sum(dim=2)  # [batch, seq_len, num_experts]
        mean_expert_freq = expert_mask.mean(dim=[0, 1])  # [num_experts]

        # 负载均衡损失
        load_balance_loss = self.num_experts * torch.sum(
            mean_router_probs * mean_expert_freq
        )

        return self.load_balance_weight * load_balance_loss


class SharedWeightMoE(nn.Module):
    """
    共享权重MoE层
    完整的MoE实现，包含路由和专家
    """

    def __init__(
        self,
        hidden_size: int,
        shared_intermediate_size: int,
        expert_intermediate_size: int,
        num_experts: int,
        top_k: int = 2,
        router_hidden_size: int = 256,
        hidden_act: str = "silu",
        noise_std: float = 0.1,
        load_balance_weight: float = 0.01,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k

        # 专家模块
        self.expert = SharedWeightExpert(
            hidden_size,
            shared_intermediate_size,
            expert_intermediate_size,
            num_experts,
            hidden_act,
            dropout,
        )

        # 路由器
        self.router = MultiRouteRouter(
            hidden_size,
            num_experts,
            top_k,
            router_hidden_size,
            noise_std,
            load_balance_weight,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        MoE前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]

        Returns:
            output: MoE输出
            load_balance_loss: 负载均衡损失
        """
        batch_size, seq_len, hidden_size = hidden_states.shape

        # 路由
        router_probs, expert_indices, expert_weights = self.router(hidden_states)

        # 初始化输出
        output = torch.zeros_like(hidden_states)

        # 并行计算所有专家
        # 为了效率，我们将相同专家的token分组处理
        for k in range(self.top_k):
            # 当前top-k的专家索引和权重
            current_indices = expert_indices[:, :, k]  # [batch, seq_len]
            current_weights = expert_weights[:, :, k : k + 1]  # [batch, seq_len, 1]

            # 对每个专家
            for expert_idx in range(self.num_experts):
                # 找到需要这个专家的token
                expert_mask = current_indices == expert_idx  # [batch, seq_len]

                if not expert_mask.any():
                    continue

                # 提取这些token
                expert_input = hidden_states[expert_mask]  # [num_tokens, hidden_size]

                # 专家计算
                expert_output = self.expert(
                    expert_input.unsqueeze(0).unsqueeze(0), expert_idx
                )
                expert_output = expert_output.squeeze(0).squeeze(0)

                # 加权累加
                weights = current_weights[expert_mask]
                output[expert_mask] += weights * expert_output

        # 计算负载均衡损失
        load_balance_loss = self.router.compute_load_balance_loss(
            router_probs, expert_indices
        )

        return output, load_balance_loss


class DynamicDepthGate(nn.Module):
    """
    动态深度门控
    根据输入复杂度决定是否跳过当前层
    """

    def __init__(
        self,
        hidden_size: int,
        gate_hidden_size: int = 256,
        threshold: float = 0.5,
    ):
        super().__init__()
        self.threshold = threshold

        # 门控网络
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, gate_hidden_size),
            nn.SiLU(),
            nn.Linear(gate_hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        门控前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]

        Returns:
            gated_output: 门控后的输出
            skip_ratio: 跳过比例
        """
        # 计算门控分数 (基于token平均)
        gate_scores = self.gate(hidden_states.mean(dim=1))  # [batch, 1]

        # 决定是否跳过
        skip_mask = gate_scores < self.threshold

        # 门控输出
        gated_output = hidden_states * gate_scores.unsqueeze(1)

        return gated_output, skip_mask.float().mean()


class MoETransformerBlock(nn.Module):
    """
    完整的MoE Transformer块
    包含注意力层和MoE FFN层
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        shared_intermediate_size: int,
        expert_intermediate_size: int,
        num_experts: int,
        top_k: int = 2,
        max_position_embeddings: int = 8192,
        rotation_strategy: str = "layer_wise",
        use_linear_attention: bool = True,
        linear_ratio: float = 0.5,
        use_dynamic_depth: bool = True,
        dropout: float = 0.1,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.use_dynamic_depth = use_dynamic_depth

        # LayerNorm
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)

        # 注意力层
        if use_linear_attention:
            from .linear_attention import HybridAttention

            self.attention = HybridAttention(
                hidden_size, num_heads, head_dim, linear_ratio, dropout=dropout
            )
        else:
            from .rotary_qkv import RotaryMultiHeadAttention

            self.attention = RotaryMultiHeadAttention(
                hidden_size,
                num_heads,
                head_dim,
                max_position_embeddings,
                rotation_strategy,
                dropout,
            )

        # MoE FFN
        self.moe = SharedWeightMoE(
            hidden_size,
            shared_intermediate_size,
            expert_intermediate_size,
            num_experts,
            top_k,
            hidden_act="silu",
            dropout=dropout,
        )

        # 动态深度门控
        if use_dynamic_depth:
            self.depth_gate = DynamicDepthGate(hidden_size)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Transformer块前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            attention_mask: 注意力掩码
            past_key_value: KV缓存
            use_cache: 是否使用缓存

        Returns:
            hidden_states: 输出
            present_key_value: KV缓存
            load_balance_loss: 负载均衡损失
        """
        residual = hidden_states

        # 动态深度检查
        if self.use_dynamic_depth:
            hidden_states, skip_ratio = self.depth_gate(hidden_states)
            if skip_ratio > 0.9:  # 大部分token跳过
                return (
                    residual,
                    past_key_value,
                    torch.tensor(0.0, device=hidden_states.device),
                )

        # 注意力
        hidden_states = self.input_layernorm(hidden_states)
        if hasattr(self.attention, "forward"):
            if "HybridAttention" in str(type(self.attention)):
                hidden_states = self.attention(hidden_states, attention_mask)
                present_key_value = None
            else:
                hidden_states, present_key_value = self.attention(
                    hidden_states,
                    self.layer_idx,
                    attention_mask,
                    past_key_value,
                    use_cache,
                )
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states

        # MoE FFN
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, load_balance_loss = self.moe(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, present_key_value, load_balance_loss


if __name__ == "__main__":
    # 测试共享权重MoE
    batch_size = 2
    seq_len = 128
    hidden_size = 256
    num_experts = 8
    top_k = 2

    # 创建MoE层
    moe = SharedWeightMoE(
        hidden_size=hidden_size,
        shared_intermediate_size=512,
        expert_intermediate_size=256,
        num_experts=num_experts,
        top_k=top_k,
    )

    x = torch.randn(batch_size, seq_len, hidden_size)
    output, loss = moe(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Load balance loss: {loss.item():.4f}")

    # 参数统计
    total_params = sum(p.numel() for p in moe.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # 对比标准MoE
    standard_moe_params = (
        num_experts * 3 * hidden_size * hidden_size
    )  # 每个专家独立的FFN
    shared_moe_params = (
        3 * hidden_size * 512 + num_experts * 3 * 512 * 256
    )  # 共享核心 + 路由特定
    print(f"Standard MoE params: {standard_moe_params:,}")
    print(f"Shared MoE params: {shared_moe_params:,}")
    print(
        f"Parameter reduction: {(1 - shared_moe_params / standard_moe_params) * 100:.1f}%"
    )
